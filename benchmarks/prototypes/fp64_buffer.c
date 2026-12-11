/* Read-only CPython buffer prototype. It is never imported by NIL. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>

typedef struct {
    PyObject_HEAD
    Py_ssize_t count;
    Py_ssize_t stride;
    double *data;
} Fp64Buffer;

static void buffer_dealloc(Fp64Buffer *self) {
    PyMem_Free(self->data);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static int buffer_export(Fp64Buffer *self, Py_buffer *view, int flags) {
    if (PyBuffer_FillInfo(view, (PyObject *)self, self->data,
                         self->count * self->stride, 1, flags) < 0) {
        return -1;
    }
    view->itemsize = self->stride;
    if (flags & PyBUF_FORMAT) {
        view->format = "d";
    }
    if ((flags & PyBUF_ND) == PyBUF_ND) {
        view->shape = &self->count;
    }
    if ((flags & PyBUF_STRIDES) == PyBUF_STRIDES) {
        view->strides = &self->stride;
    }
    return 0;
}

static PyBufferProcs buffer_methods = {
    .bf_getbuffer = (getbufferproc)buffer_export,
};

static PyTypeObject buffer_type = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_fp64_buffer.Buffer",
    .tp_basicsize = sizeof(Fp64Buffer),
    .tp_dealloc = (destructor)buffer_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .tp_as_buffer = &buffer_methods,
};

static PyObject *from_bytes(PyObject *module, PyObject *value) {
    (void)module;
    char *source;
    Py_ssize_t size;
    if (PyBytes_AsStringAndSize(value, &source, &size) < 0) {
        return NULL;
    }
    if (size == 0 || size % sizeof(double) != 0) {
        PyErr_SetString(PyExc_ValueError, "Expected nonempty complete doubles");
        return NULL;
    }

    Fp64Buffer *buffer = PyObject_New(Fp64Buffer, &buffer_type);
    if (buffer == NULL) {
        return NULL;
    }
    buffer->stride = sizeof(double);
    buffer->count = size / buffer->stride;
    buffer->data = PyMem_Malloc(size);
    if (buffer->data == NULL) {
        Py_DECREF(buffer);
        return PyErr_NoMemory();
    }
    memcpy(buffer->data, source, size);
    return (PyObject *)buffer;
}

static PyMethodDef module_methods[] = {
    {"from_bytes", from_bytes, METH_O, "Copy native-endian doubles into an owned buffer."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_fp64_buffer",
    .m_size = -1,
    .m_methods = module_methods,
};

PyMODINIT_FUNC PyInit__fp64_buffer(void) {
    if (PyType_Ready(&buffer_type) < 0) {
        return NULL;
    }
    return PyModule_Create(&module_def);
}
