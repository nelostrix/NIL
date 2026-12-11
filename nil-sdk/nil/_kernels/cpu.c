#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>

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

static PyObject *matmul(PyObject *self, PyObject *args) {
    PyObject *a, *b;
    Py_ssize_t m, k, n;
    if (!PyArg_ParseTuple(args, "OOnnn", &a, &b, &m, &k, &n)) return NULL;
    for (int i = 2; i < 5; ++i) {
        if (!PyLong_CheckExact(PyTuple_GET_ITEM(args, i))) {
            PyErr_SetString(PyExc_ValueError, "Dimensions must be integers"); return NULL;
        }
    }
    /* Division checks precede multiplication, including hostile direct calls. */
    if (m <= 0 || k <= 0 || n <= 0 || m > 100000 || k > 100000 || n > 100000 ||
        m > 100000/k || k > 100000/n || m > 100000/n) {
        PyErr_SetString(PyExc_ValueError, "Kernel dimension or element budget exceeded"); return NULL;
    }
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

static PyMethodDef methods[] = {
    {"matmul", matmul, METH_VARARGS, "Bounded row-major float64 matrix multiplication."},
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
