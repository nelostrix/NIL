#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static double *buffer(PyObject *object, Py_ssize_t count) {
    /* Numeric conversion can call Python code. Keep a stable sequence of references. */
    PyObject *sequence = PySequence_Tuple(object);
    if (!sequence) return NULL;
    if (PyTuple_GET_SIZE(sequence) != count) {
        Py_DECREF(sequence);
        PyErr_SetString(PyExc_ValueError, "Kernel input shape differs");
        return NULL;
    }
    double *values = PyMem_Malloc((size_t)count * sizeof(double));
    if (!values) { Py_DECREF(sequence); PyErr_NoMemory(); return NULL; }
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *value = PyTuple_GET_ITEM(sequence, i);
        if (PyFloat_CheckExact(value)) {
            values[i] = PyFloat_AS_DOUBLE(value);
        } else {
            values[i] = PyFloat_AsDouble(value);
            if (PyErr_Occurred()) {
                PyMem_Free(values); Py_DECREF(sequence); return NULL;
            }
        }
        if (!isfinite(values[i])) {
            PyMem_Free(values); Py_DECREF(sequence);
            PyErr_SetString(PyExc_ValueError, "Kernel values must be finite");
            return NULL;
        }
    }
    Py_DECREF(sequence);
    return values;
}

static void multiply(const double *restrict left, const double *restrict right,
                     double *restrict output, Py_ssize_t m, Py_ssize_t k, Py_ssize_t n) {
    enum { TILE_ROWS = 4, TILE_COLUMNS = 8 };
    const Py_ssize_t full_rows = k >= 16 ? m / TILE_ROWS * TILE_ROWS : 0;
    const Py_ssize_t full_columns = n / TILE_COLUMNS * TILE_COLUMNS;
    for (Py_ssize_t i = 0; i < full_rows; i += TILE_ROWS) {
        for (Py_ssize_t j = 0; j < full_columns; j += TILE_COLUMNS) {
            double accumulators[TILE_ROWS][TILE_COLUMNS] = {{0.0}};
            for (Py_ssize_t p = 0; p < k; ++p) {
                const double *rhs = right + p*n + j;
                for (Py_ssize_t row = 0; row < TILE_ROWS; ++row) {
                    const double coefficient = left[(i + row)*k + p];
                    for (Py_ssize_t column = 0; column < TILE_COLUMNS; ++column)
                        accumulators[row][column] += coefficient * rhs[column];
                }
            }
            for (Py_ssize_t row = 0; row < TILE_ROWS; ++row)
                for (Py_ssize_t column = 0; column < TILE_COLUMNS; ++column)
                    output[(i + row)*n + j + column] = accumulators[row][column];
        }
    }
    /* Remainder rows and columns use the same per-output accumulation order. */
    for (Py_ssize_t i = 0; i < m; ++i) {
        const Py_ssize_t start = i < full_rows ? full_columns : 0;
        if (start == n) continue;
        for (Py_ssize_t p = 0; p < k; ++p)
            for (Py_ssize_t j = start; j < n; ++j)
                output[i*n+j] += left[i*k+p] * right[p*n+j];
    }
}

static int matrix_dimensions(PyObject *args, int first, Py_ssize_t m, Py_ssize_t k, Py_ssize_t n) {
    for (int i = first; i < first + 3; ++i) {
        if (!PyLong_CheckExact(PyTuple_GET_ITEM(args, i))) {
            PyErr_SetString(PyExc_ValueError, "Dimensions must be integers"); return 0;
        }
    }
    /* Division checks precede multiplication, including hostile direct calls. */
    if (m <= 0 || k <= 0 || n <= 0 || m > 100000 || k > 100000 || n > 100000 ||
        m > 100000/k || k > 100000/n || m > 100000/n) {
        PyErr_SetString(PyExc_ValueError, "Kernel dimension or element budget exceeded"); return 0;
    }
    return 1;
}

static PyObject *matmul(PyObject *self, PyObject *args) {
    PyObject *a, *b;
    Py_ssize_t m, k, n;
    if (!PyArg_ParseTuple(args, "OOnnn", &a, &b, &m, &k, &n)) return NULL;
    if (!matrix_dimensions(args, 2, m, k, n)) return NULL;
    double *left = buffer(a, m*k);
    if (!left) return NULL;
    double *right = buffer(b, k*n);
    if (!right) { PyMem_Free(left); return NULL; }
    double *output = PyMem_Calloc((size_t)(m*n), sizeof(double));
    if (!output) { PyMem_Free(left); PyMem_Free(right); return PyErr_NoMemory(); }
    Py_BEGIN_ALLOW_THREADS
    multiply(left, right, output, m, k, n);
    Py_END_ALLOW_THREADS
    PyMem_Free(left); PyMem_Free(right);
    PyObject *result = PyList_New(m*n);
    if (!result) { PyMem_Free(output); return NULL; }
    for (Py_ssize_t i = 0; i < m*n; ++i) {
        if (!isfinite(output[i])) {
            PyMem_Free(output); Py_DECREF(result);
            PyErr_SetString(PyExc_ValueError, "Nonfinite kernel output"); return NULL;
        }
        PyObject *value = PyFloat_FromDouble(output[i]);
        if (!value) { PyMem_Free(output); Py_DECREF(result); return NULL; }
        PyList_SET_ITEM(result, i, value);
    }
    PyMem_Free(output);
    return result;
}

static int float_view(PyObject *object, Py_buffer *view, Py_ssize_t count, int writable) {
    int flags = PyBUF_FORMAT | PyBUF_C_CONTIGUOUS;
    if (writable) flags |= PyBUF_WRITABLE;
    if (PyObject_GetBuffer(object, view, flags) < 0) return 0;
    if (sizeof(float) == 4 && view->ndim == 1 && view->itemsize == 4 &&
        view->format && strcmp(view->format, "f") == 0 && view->len == count * 4 &&
        (uintptr_t)view->buf % _Alignof(float) == 0) return 1;
    PyBuffer_Release(view);
    PyErr_SetString(PyExc_ValueError, "Expected an aligned contiguous native FP32 buffer of the declared length");
    return 0;
}

static int overlaps(const Py_buffer *left, const Py_buffer *right) {
    uintptr_t a = (uintptr_t)left->buf, b = (uintptr_t)right->buf;
    return a <= b ? b - a < (uintptr_t)left->len : a - b < (uintptr_t)right->len;
}

static int finite_f32(const float *values, Py_ssize_t count) {
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (!isfinite(values[i])) {
            PyErr_SetString(PyExc_ValueError, "Nonfinite FP32 kernel value");
            return 0;
        }
    }
    return 1;
}

static PyObject *matmul_f32(PyObject *self, PyObject *args) {
    PyObject *a, *b, *result, *transpose_a, *transpose_b;
    Py_ssize_t m, k, n;
    Py_buffer left = {0}, right = {0}, output = {0};
    PyObject *status = NULL;
    if (!PyArg_ParseTuple(args, "OOOnnnOO", &a, &b, &result, &m, &k, &n, &transpose_a, &transpose_b)) return NULL;
    if (!matrix_dimensions(args, 3, m, k, n)) return NULL;
    if (!PyBool_Check(transpose_a) || !PyBool_Check(transpose_b)) {
        PyErr_SetString(PyExc_TypeError, "Transpose flags must be boolean");
        return NULL;
    }
    if (!float_view(a, &left, m*k, 0) || !float_view(b, &right, k*n, 0) ||
        !float_view(result, &output, m*n, 1)) goto done;
    if (overlaps(&left, &output) || overlaps(&right, &output)) {
        PyErr_SetString(PyExc_ValueError, "FP32 kernel output overlaps an input");
        goto done;
    }
    const float *lhs = left.buf, *rhs = right.buf;
    float *values = output.buf;
    if (!finite_f32(lhs, m*k) || !finite_f32(rhs, k*n)) goto done;

    /* Keep the GIL while borrowing buffers from Python callers. */
    memset(values, 0, (size_t)output.len);
    for (Py_ssize_t i = 0; i < m; ++i) {
        for (Py_ssize_t p = 0; p < k; ++p) {
            float value = transpose_a == Py_True ? lhs[p*m+i] : lhs[i*k+p];
            if (transpose_b == Py_True) {
                for (Py_ssize_t j = 0; j < n; ++j) values[i*n+j] += value * rhs[j*k+p];
            } else {
                for (Py_ssize_t j = 0; j < n; ++j) values[i*n+j] += value * rhs[p*n+j];
            }
        }
    }
    if (finite_f32(values, m*n)) status = Py_NewRef(Py_None);
done:
    if (output.obj) PyBuffer_Release(&output);
    if (right.obj) PyBuffer_Release(&right);
    if (left.obj) PyBuffer_Release(&left);
    return status;
}

static PyObject *add_f32(PyObject *self, PyObject *args) {
    PyObject *a, *b, *result;
    Py_ssize_t count;
    Py_buffer left = {0}, right = {0}, output = {0};
    PyObject *status = NULL;
    if (!PyArg_ParseTuple(args, "OOOn", &a, &b, &result, &count)) return NULL;
    if (!PyLong_CheckExact(PyTuple_GET_ITEM(args, 3)) || count <= 0 || count > 100000) {
        PyErr_SetString(PyExc_ValueError, "FP32 gradient element budget exceeded");
        return NULL;
    }
    if (!float_view(a, &left, count, 0) || !float_view(b, &right, count, 0) ||
        !float_view(result, &output, count, 1)) goto done;
    if (overlaps(&left, &output) || overlaps(&right, &output)) {
        PyErr_SetString(PyExc_ValueError, "FP32 kernel output overlaps an input");
        goto done;
    }
    const float *lhs = left.buf, *rhs = right.buf;
    float *values = output.buf;
    for (Py_ssize_t i = 0; i < count; ++i) values[i] = lhs[i] + rhs[i];
    if (finite_f32(values, count)) status = Py_NewRef(Py_None);
done:
    if (output.obj) PyBuffer_Release(&output);
    if (right.obj) PyBuffer_Release(&right);
    if (left.obj) PyBuffer_Release(&left);
    return status;
}

static PyMethodDef methods[] = {
    {"matmul", matmul, METH_VARARGS, "Bounded row-major float64 matrix multiplication."},
    {"matmul_f32", matmul_f32, METH_VARARGS, "Bounded FP32 matrix multiplication into an output buffer."},
    {"add_f32", add_f32, METH_VARARGS, "Accumulate FP32 gradients into a separate output buffer."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_nil_cpu_kernels", "Explicit NIL-owned CPU kernel, ABI 1.", -1, methods
};
PyMODINIT_FUNC PyInit__nil_cpu_kernels(void) {
    PyObject *result = PyModule_Create(&module);
    if (result && PyModule_AddIntConstant(result, "abi_version", 1) < 0) {
        Py_DECREF(result); return NULL;
    }
    return result;
}
