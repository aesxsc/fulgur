#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <fulgur.h>
#include <stdlib.h>
#include <string.h>
#ifdef FG_PY_CUDA_DEVICE_API
#include <cuda_runtime_api.h>
#include <fulgur_cuda.h>
#endif

static PyObject *Error;
static PyTypeObject Encoder, Decoder, CudaEncoder, CudaDecoder;
static const char *levels[] = {NULL, "lz", "fast", "high", NULL, "extreme"};
static const char *backends[] = {"none", "auto", "cpu", "cuda"};

typedef struct {
    PyObject_HEAD
    fg_encoder *host;
    fg_decoder *host_dec;
    fg_preset level;
    fg_backend backend;
    int device, queues, busy, closed, poisoned;
#ifdef FG_PY_CUDA_DEVICE_API
    fg_cuda_encoder *enc;
    fg_cuda_decoder *dec;
    void *slot;
#endif
} Context;

static PyObject *fail(fg_status status, const char *detail) {
    const char *base = fg_status_string(status);
    const char *extra = detail ? detail : fg_last_error();
    PyObject *msg = NULL;
    if (detail) {
        msg = PyUnicode_FromString(detail);
    } else if (extra && extra[0]) {
        msg = PyUnicode_FromFormat("%s: %s", base, extra);
    } else {
        msg = PyUnicode_FromString(base);
    }
    if (!msg)
        return NULL;
    PyObject *exc = PyObject_CallOneArg(Error, msg);
    Py_DECREF(msg);
    if (exc) {
        PyObject *code = PyLong_FromLong(status);
        PyObject *det = PyUnicode_FromString(extra ? extra : "");
        if (code && det && PyObject_SetAttrString(exc, "status", code) == 0 &&
            PyObject_SetAttrString(exc, "detail", det) == 0)
            PyErr_SetObject(Error, exc);
        Py_XDECREF(code);
        Py_XDECREF(det);
        Py_DECREF(exc);
    }
    fg_clear_last_error();
    return NULL;
}
static PyObject *fail_context(const Context *c, fg_status status) {
    if (c && status == FG_UNSUPPORTED && c->level == FG_EXTREME &&
        c->backend == FG_BACKEND_CUDA && !(fg_build_features() & FG_FEATURE_CUDA_EXTREME))
        return fail(status, "CUDA extreme is not enabled in this build; rebuild with "
                            "FULGUR_BWT=ON and FULGUR_LIBCUBWT_SOURCE_DIR, link an installed "
                            "CUDA SDK, or use backend='cpu'/'auto'");
    return fail(status, NULL);
}
static PyObject *invalid(const char *msg) {
    PyErr_SetString(PyExc_ValueError, msg);
    return NULL;
}
static int acquire_context(Context *c, int closing) {
    if (!c)
        return 1;
    if (c->closed || c->busy) {
        PyErr_SetString(PyExc_RuntimeError,
                        c->closed ? "context is closed" : "context is already in use");
        return 0;
    }
    if (c->poisoned && !closing) {
        PyErr_SetString(PyExc_RuntimeError, "CUDA context failed; close it and create a new one");
        return 0;
    }
    c->busy = 1;
    return 1;
}
static int begin(Context *c) { return acquire_context(c, 0); }

static void check_context(Context *c, fg_status s) {
    if (c && (s == FG_GPU_ERROR || s == FG_NO_MEMORY))
        c->poisoned = 1;
}

static int options(Context *c, const char *level, const char *backend, int device, int queues) {
    for (int i = 1; i <= FG_EXTREME; i++)
        if (levels[i] && !strcmp(level, levels[i]))
            c->level = (fg_preset)i;
    for (int i = 1; i <= 3; i++)
        if (!strcmp(backend, backends[i]))
            c->backend = (fg_backend)i;
    if (!c->level) {
        if (!strcmp(level, "balanced"))
            invalid("balanced was promoted to 'fast'; use level='fast' (or level='lz' for raw LZ)");
        else if (!strcmp(level, "max-ratio"))
            invalid("max-ratio was retired; use level='extreme'");
        else
            invalid("expected fast, high, extreme, or lz");
    } else if (!c->backend)
        invalid("expected auto, cpu or cuda");
    else if (device < -1 || (device != -1 && c->backend != FG_BACKEND_CUDA))
        invalid("device must be -1 unless using CUDA with a nonnegative device index");
    else if (queues < 1 || queues > 8)
        invalid("queues must be between 1 and 8");
    else {
        c->device = device;
        c->queues = queues;
        return 1;
    }
    return 0;
}
static fg_status open_host(Context *c) {
    fg_status s = fg_encoder_create_with_backend(&c->host, c->level, c->backend, c->device);
    if (s == FG_OK)
        c->backend = fg_encoder_backend(c->host);
    return s;
}

#ifdef FG_PY_CUDA_DEVICE_API
// All runtime calls, including slot management, execute on the owning device.
static fg_status select_device(Context *c, int *old) {
    if (cudaGetDevice(old) != cudaSuccess)
        return FG_GPU_ERROR;
    if (*old != c->device && cudaSetDevice(c->device) != cudaSuccess)
        return FG_GPU_ERROR;
    return FG_OK;
}
static fg_status restore(Context *c, int old, fg_status s) {
    if (old != c->device && cudaSetDevice(old) != cudaSuccess)
        return FG_GPU_ERROR;
    return s;
}
static fg_status open_gpu(Context *c, int encode) {
    int old;
    if (c->device == -1)
        c->device = 0;
    fg_status s = select_device(c, &old);
    if (s != FG_OK)
        return s;
    s = encode ? fg_cuda_encoder_create(&c->enc, c->level, c->device, c->queues)
               : fg_cuda_decoder_create(&c->dec);
    if (s == FG_OK) {
        cudaError_t e =
            cudaMalloc(&c->slot, encode ? sizeof(size_t) : sizeof(fg_cuda_decode_result));
        if (e != cudaSuccess)
            s = e == cudaErrorMemoryAllocation ? FG_NO_MEMORY : FG_GPU_ERROR;
    }
    return restore(c, old, s);
}
#endif
static fg_status release(Context *c) {
    if (c->host) {
        fg_encoder_destroy(c->host);
        c->host = NULL;
    }
    if (c->host_dec) {
        fg_decoder_destroy(c->host_dec);
        c->host_dec = NULL;
    }
#ifdef FG_PY_CUDA_DEVICE_API
    if (c->enc || c->dec || c->slot) {
        int old;
        fg_status s = select_device(c, &old);
        if (s != FG_OK)
            return s;
        if (c->enc)
            fg_cuda_encoder_destroy(c->enc);
        if (c->dec)
            fg_cuda_decoder_destroy(c->dec);
        c->enc = NULL;
        c->dec = NULL;
        if (c->slot && cudaFree(c->slot) != cudaSuccess)
            s = FG_GPU_ERROR;
        c->slot = NULL;
        return restore(c, old, s);
    }
#endif
    return FG_OK;
}
static PyObject *create(PyTypeObject *type, PyObject *args, PyObject *kw) {
    static char *host_kw[] = {"level", "backend", "device", NULL},
                *enc_kw[] = {"level", "device", "queues", NULL}, *dec_kw[] = {"device", NULL};
    const char *level = "high", *backend = "cuda";
    int device = -1, queues = 1;
    if (type == &Encoder) {
        backend = "auto";
        if (!PyArg_ParseTupleAndKeywords(args, kw, "|ssi:Encoder", host_kw, &level, &backend,
                                         &device))
            return NULL;
    } else if (type == &Decoder) {
        static char *none_kw[] = {NULL};
        if (!PyArg_ParseTupleAndKeywords(args, kw, ":Decoder", none_kw))
            return NULL;
    } else {
#ifndef FG_PY_CUDA_DEVICE_API
        (void)enc_kw;
        (void)dec_kw;
        return fail(FG_UNSUPPORTED, "CUDA device API is unavailable in this build");
#else
        if (type == &CudaEncoder) {
            if (!PyArg_ParseTupleAndKeywords(args, kw, "|sii:CudaEncoder", enc_kw, &level, &device,
                                             &queues))
                return NULL;
            if (!strcmp(level, "extreme"))
                return invalid("CudaEncoder supports lz, fast and high");
        } else if (!PyArg_ParseTupleAndKeywords(args, kw, "|i:CudaDecoder", dec_kw, &device))
            return NULL;
#endif
    }
    Context *c = (Context *)type->tp_alloc(type, 0);
    if (!c)
        return NULL;
    if (type == &Decoder) {
        c->backend = FG_BACKEND_CPU;
    } else if (!options(c, level, backend, device, queues)) {
        Py_DECREF(c);
        return NULL;
    }
    if (type == &CudaDecoder)
        c->backend = FG_BACKEND_NONE;
    fg_status s = FG_UNSUPPORTED;
    Py_BEGIN_ALLOW_THREADS
    if (type == &Encoder)
        s = open_host(c);
    else if (type == &Decoder)
        s = fg_decoder_create(&c->host_dec);
#ifdef FG_PY_CUDA_DEVICE_API
    else
        s = open_gpu(c, type == &CudaEncoder);
#endif
    Py_END_ALLOW_THREADS
    if (s != FG_OK) {
        PyObject *err = fail_context(c, s);
        Py_DECREF(c);
        return err;
    }
    return (PyObject *)c;
}
static void destroy(Context *c) {
    Py_BEGIN_ALLOW_THREADS
    release(c);
    Py_END_ALLOW_THREADS
    Py_TYPE(c)->tp_free((PyObject *)c);
}
static PyObject *close_context(Context *c, PyObject *ignored) {
    if (c->closed)
        Py_RETURN_NONE;
    if (!acquire_context(c, 1))
        return NULL;
    fg_status s;
    Py_BEGIN_ALLOW_THREADS
    s = release(c);
    Py_END_ALLOW_THREADS
    c->closed = s == FG_OK;
    if (!c->closed)
        c->poisoned = 1;
    c->busy = 0;
    if (s != FG_OK)
        return fail(s, NULL);
    Py_RETURN_NONE;
}
static PyObject *enter(Context *c, PyObject *ignored) {
    if (!begin(c))
        return NULL;
    c->busy = 0;
    Py_INCREF(c);
    return (PyObject *)c;
}
static PyObject *closed(Context *c, void *p) { return PyBool_FromLong(c->closed); }
static PyObject *level_name(Context *c, void *p) { return PyUnicode_FromString(levels[c->level]); }
static PyObject *backend_name(Context *c, void *p) {
    return PyUnicode_FromString(backends[c->backend]);
}
static PyObject *device_id(Context *c, void *p) { return PyLong_FromLong(c->device); }
static PyObject *queue_count(Context *c, void *p) { return PyLong_FromLong(c->queues); }

static int overlap(uintptr_t a, size_t n, uintptr_t b, size_t m) {
    return n && m && (a <= b ? b - a < n : a - b < m);
}
static size_t bound(size_t n, int checked) {
    return checked ? fg_compress_checked_bound(n) : fg_compress_bound(n);
}
static PyObject *compress_bound(PyObject *m, PyObject *args, PyObject *kw) {
    static char *names[] = {"size", "checked", NULL};
    PyObject *size;
    int checked = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O|p:compress_bound", names, &size, &checked))
        return NULL;
    size_t n = PyLong_AsSize_t(size);
    if (PyErr_Occurred())
        return NULL;
    size_t cap = bound(n, checked);
    if (!cap)
        return PyErr_Format(PyExc_OverflowError, "compression bound exceeds size_t");
    return PyLong_FromSize_t(cap);
}
static fg_status inspect_buffer(Py_buffer *b, fg_frame_info *info) {
    fg_status s;
    info->struct_size = sizeof(*info);
    Py_BEGIN_ALLOW_THREADS
    s = fg_inspect(b->buf, b->len, info);
    Py_END_ALLOW_THREADS
    return s;
}
static PyObject *inspect_frame(PyObject *m, PyObject *args, PyObject *kw) {
    static char *names[] = {"data", NULL};
    PyObject *data;
    Py_buffer b;
    fg_frame_info f;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O:inspect", names, &data) ||
        PyObject_GetBuffer(data, &b, PyBUF_C_CONTIGUOUS) < 0)
        return NULL;
    fg_status s = inspect_buffer(&b, &f);
    PyBuffer_Release(&b);
    if (s != FG_OK)
        return fail(s, NULL);
    return Py_BuildValue("{sI,sI,sI,sK,sK}", "format", f.format, "version", f.version, "flags",
                         f.flags, "decoded_size", (unsigned long long)f.decoded_size,
                         "record_count", (unsigned long long)f.record_count);
}

// The streaming callbacks run without the GIL. No output is published until
// the codec has verified the entire stream.
typedef struct {
    const unsigned char *src;
    size_t left, limit, used, cap;
    unsigned char *out;
} Stream;
static fg_status read_span(void *user, void *dst, size_t cap, size_t *got) {
    Stream *b = user;
    *got = b->left < cap ? b->left : cap;
    if (*got) {
        memcpy(dst, b->src, *got);
        b->src += *got;
        b->left -= *got;
    }
    return FG_OK;
}
static fg_status write_span(void *user, const void *src, size_t n) {
    Stream *b = user;
    if (n > b->limit - b->used)
        return FG_NO_SPACE;
    size_t need = b->used + n;
    if (need > b->cap) {
        size_t cap = b->cap > b->limit / 2 ? b->limit : b->cap * 2;
        if (cap < need)
            cap = need;
        void *p = realloc(b->out, cap);
        if (!p)
            return FG_NO_MEMORY;
        b->out = p;
        b->cap = cap;
    }
    if (n)
        memcpy(b->out + b->used, src, n);
    b->used = need;
    return FG_OK;
}
static PyObject *stream_decode(Context *c, Py_buffer *src, size_t limit) {
    Stream b = {src->buf, (size_t)src->len, limit, 0, 0, NULL};
    fg_status s;
    fg_backend backend = FG_BACKEND_NONE;
    Py_BEGIN_ALLOW_THREADS
#ifdef FG_PY_CUDA_DEVICE_API
    if (c && c->dec) {
        int old;
        s = select_device(c, &old);
        if (s == FG_OK) {
            s = fg_cuda_decompress_stream(c->dec, read_span, write_span, &b, &backend);
            s = restore(c, old, s);
        }
    } else
#endif
    if (c && c->host_dec)
        s = fg_decoder_decompress_stream(c->host_dec, read_span, write_span, &b, 0);
    else
        s = fg_decompress_stream(read_span, write_span, &b);
    Py_END_ALLOW_THREADS
    if (c && !c->host_dec) {
        check_context(c, s);
        if (s == FG_OK)
            c->backend = backend;
    }
    PyObject *out = s == FG_OK ? PyBytes_FromStringAndSize((char *)b.out, b.used) : fail(s, NULL);
    free(b.out);
    return out;
}

static PyObject *host_operation(Context *c, int encode, PyObject *data, PyObject *dst, int checked,
                                PyObject *maximum) {
    Py_buffer src = {0}, target = {0};
    PyObject *out = NULL, *result = NULL;
    size_t cap = 0, written = 0, limit = PY_SSIZE_T_MAX;
    fg_status s;
    fg_backend backend = FG_BACKEND_NONE;
    if (c && !encode)
        c->backend = FG_BACKEND_NONE;
    if (maximum && maximum != Py_None) {
        limit = PyLong_AsSize_t(maximum);
        if (PyErr_Occurred())
            return NULL;
        if (limit > PY_SSIZE_T_MAX)
            limit = PY_SSIZE_T_MAX;
    }
    if (PyObject_GetBuffer(data, &src, PyBUF_C_CONTIGUOUS) < 0)
        return NULL;
    if (dst) {
        if (PyObject_GetBuffer(dst, &target, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) < 0)
            goto done;
        if (overlap((uintptr_t)src.buf, src.len, (uintptr_t)target.buf, target.len)) {
            invalid("source and destination overlap");
            goto done;
        }
        cap = target.len;
    } else {
        if (encode) {
            cap = bound(src.len, checked);
            if (!cap || cap > PY_SSIZE_T_MAX) {
                PyErr_SetString(PyExc_OverflowError,
                                "compression bound exceeds Python bytes limit");
                goto done;
            }
        } else {
            fg_frame_info info;
            s = inspect_buffer(&src, &info);
            if (s != FG_OK) {
                fail(s, NULL);
                goto done;
            }
            if (!(info.flags & FG_FRAME_SIZE_KNOWN)) {
                result = stream_decode(c, &src, limit);
                goto done;
            }
            if (info.decoded_size > limit) {
                fail(FG_NO_SPACE, "decoded size exceeds output limit");
                goto done;
            }
            cap = (size_t)info.decoded_size;
        }
        out = PyBytes_FromStringAndSize(NULL, cap);
        if (!out)
            goto done;
        target.buf = PyBytes_AS_STRING(out);
    }
    Py_BEGIN_ALLOW_THREADS
    if (encode) {
        if (!c->host && c->backend == FG_BACKEND_AUTO && src.len < (256u << 10))
            c->backend = FG_BACKEND_CPU;
        s = c->host ? FG_OK : open_host(c);
        if (s == FG_OK)
            s = (checked ? fg_compress_checked : fg_compress)(
                c->host, src.buf, src.len, target.buf, cap, &written);
    }
#ifdef FG_PY_CUDA_DEVICE_API
    else if (c && c->dec) {
        int old;
        s = select_device(c, &old);
        if (s == FG_OK) {
            s = fg_cuda_decompress_host(c->dec, src.buf, src.len, target.buf, cap, &written,
                                        &backend);
            s = restore(c, old, s);
        }
    }
#endif
    else if (c && c->host_dec)
        s = fg_decoder_decompress(c->host_dec, src.buf, src.len, target.buf, cap, &written);
    else
        s = fg_decompress(src.buf, src.len, target.buf, cap, &written);
    Py_END_ALLOW_THREADS
    if (!encode && c && !c->host_dec) check_context(c, s);
    if (s != FG_OK) {
        fail_context(c, s);
        goto done;
    }
    if (written > cap || (!dst && !encode && written != cap)) {
        fail(FG_BAD_DATA, "inconsistent output length");
        goto done;
    }
    if (c && !encode && !c->host_dec)
        c->backend = backend;
    if (dst)
        result = PyLong_FromSize_t(written);
    else if (written == cap || _PyBytes_Resize(&out, written) == 0) {
        result = out;
        out = NULL;
    }
done:
    Py_XDECREF(out);
    if (target.obj)
        PyBuffer_Release(&target);
    PyBuffer_Release(&src);
    return result;
}

static PyObject *compress_args(Context *c, PyObject *args, PyObject *kw, int into) {
    static char *single[] = {"data", "level", "backend", "device", "checked", NULL},
                *pair[] = {"src", "dst", "level", "backend", "device", "checked", NULL};
    static char *reuse[] = {"data", "checked", NULL},
                *reuse_pair[] = {"src", "dst", "checked", NULL};
    PyObject *src, *dst = NULL;
    const char *level = "high", *backend = "auto";
    int device = -1, checked = 0;
    if (c) {
        if (!(into ? PyArg_ParseTupleAndKeywords(args, kw, "OO|p", reuse_pair, &src, &dst, &checked)
                   : PyArg_ParseTupleAndKeywords(args, kw, "O|p", reuse, &src, &checked)))
            return NULL;
        if (!begin(c))
            return NULL;
        PyObject *result = host_operation(c, 1, src, dst, checked, NULL);
        c->busy = 0;
        return result;
    }
    if (!(into ? PyArg_ParseTupleAndKeywords(args, kw, "OO|ssip", pair, &src, &dst, &level,
                                             &backend, &device, &checked)
               : PyArg_ParseTupleAndKeywords(args, kw, "O|ssip", single, &src, &level, &backend,
                                             &device, &checked)))
        return NULL;
    Context temp = {0};
    if (!options(&temp, level, backend, device, 1))
        return NULL;
    PyObject *result = host_operation(&temp, 1, src, dst, checked, NULL);
    Py_BEGIN_ALLOW_THREADS
    release(&temp);
    Py_END_ALLOW_THREADS
    return result;
}
static PyObject *decode_args(Context *c, PyObject *args, PyObject *kw, int into) {
    static char *pair[] = {"src", "dst", NULL}, *single[] = {"data", "max_output_size", NULL},
                *gpu[] = {"src", "max_output_size", NULL};
    PyObject *src, *dst = NULL, *maximum = NULL;
    char **kwlist = (c && !c->host_dec) ? gpu : single;
    if (!(into ? PyArg_ParseTupleAndKeywords(args, kw, "OO", pair, &src, &dst)
               : PyArg_ParseTupleAndKeywords(args, kw, "O|O", kwlist, &src, &maximum)))
        return NULL;
    if (!begin(c))
        return NULL;
    PyObject *result = host_operation(c, 0, src, dst, 0, maximum);
    if (c)
        c->busy = 0;
    return result;
}

#ifdef FG_PY_CUDA_DEVICE_API
typedef struct {
    uintptr_t ptr, stream;
    size_t size;
} Array;
static int number(PyObject *v, size_t *out) {
    if (!v || !PyLong_Check(v) || PyBool_Check(v))
        return 0;
    *out = PyLong_AsSize_t(v);
    return !PyErr_Occurred();
}
static int stream_value(PyObject *v, uintptr_t *out) {
    size_t n = 0;
    if (v && v != Py_None && (!number(v, &n) || n == 1 || n == 2)) {
        invalid("stream must be None, 0 or a CUDA stream handle greater than 2");
        return 0;
    }
    *out = n;
    return 1;
}
static size_t item_size(PyObject *v) {
    if (!v || !PyUnicode_Check(v))
        return 0;
    Py_ssize_t n;
    const char *t = PyUnicode_AsUTF8AndSize(v, &n);
    if (!t || n < 3 || n > 4 || !t[0] || !strchr("|<>=", t[0]) || t[2] < '1' || t[2] > '9')
        return 0;
    int k = t[2] - '0';
    if (n == 4) {
        if (t[3] < '0' || t[3] > '9')
            return 0;
        k = 10 * k + t[3] - '0';
    }
    switch (t[1]) {
    case 'b':
        return k == 1 ? k : 0;
    case 'i':
    case 'u':
        return k == 1 || k == 2 || k == 4 || k == 8 ? k : 0;
    case 'f':
        return k == 2 || k == 4 || k == 8 || k == 16 ? k : 0;
    case 'c':
        return k == 8 || k == 16 || k == 32 ? k : 0;
    default:
        return 0;
    }
}
static int parse_array(PyObject *obj, Array *a, int writable) {
    PyObject *d = PyObject_GetAttrString(obj, "__cuda_array_interface__");
    if (!d)
        return 0;
    int ok = 0;
    if (!PyDict_Check(d))
        goto malformed;
    PyObject *data = PyDict_GetItemString(d, "data"), *shape = PyDict_GetItemString(d, "shape"),
             *strides = PyDict_GetItemString(d, "strides"), *mask = PyDict_GetItemString(d, "mask");
    size_t version, ptr, size = item_size(PyDict_GetItemString(d, "typestr"));
    if (!number(PyDict_GetItemString(d, "version"), &version) || version < 2 || !size || !data ||
        !PyTuple_Check(data) || PyTuple_GET_SIZE(data) != 2 ||
        !number(PyTuple_GET_ITEM(data, 0), &ptr) || !PyBool_Check(PyTuple_GET_ITEM(data, 1)) ||
        !shape || !PyTuple_Check(shape) || (mask && mask != Py_None))
        goto malformed;
    if (writable && PyTuple_GET_ITEM(data, 1) == Py_True) {
        invalid("CUDA destination is read-only");
        goto done;
    }
    Py_ssize_t rank = PyTuple_GET_SIZE(shape);
    if (strides == Py_None)
        strides = NULL;
    if (strides && (!PyTuple_Check(strides) || PyTuple_GET_SIZE(strides) != rank))
        goto malformed;
    for (Py_ssize_t i = rank; i-- > 0;) {
        size_t dim, stride;
        if (!number(PyTuple_GET_ITEM(shape, i), &dim))
            goto malformed;
        if (strides && (!number(PyTuple_GET_ITEM(strides, i), &stride) || stride != size)) {
            invalid("CUDA array must have C-contiguous strides");
            goto done;
        }
        if (size && dim > SIZE_MAX / size) {
            PyErr_SetString(PyExc_OverflowError, "CUDA array size overflow");
            goto done;
        }
        size *= dim;
    }
    if (size && (!ptr || ptr > UINTPTR_MAX - size))
        goto malformed;
    a->size = size;
    a->ptr = size ? ptr : 0;
    ok = stream_value(PyDict_GetItemString(d, "stream"), &a->stream);
    goto done;
malformed:
    invalid("invalid CUDA array interface (expected version >= 2, numeric typestr, shape and "
            "unmasked data)");
done:
    Py_DECREF(d);
    return ok;
}
static int accessible(Array a, int device) {
    if (!a.size)
        return 1;
    struct cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, (void *)a.ptr) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return (attr.type == cudaMemoryTypeDevice && attr.device == device) ||
           (attr.type == cudaMemoryTypeManaged && attr.devicePointer == (void *)a.ptr);
}
static fg_status device_call(Context *c, Array a, Array b, cudaStream_t stream, size_t *written,
                             int *bad_pointer) {
    int old;
    fg_status s = select_device(c, &old);
    if (s != FG_OK)
        return s;
    if (!accessible(a, c->device) || !accessible(b, c->device)) {
        *bad_pointer = 1;
        return restore(c, old, FG_INVALID_ARGUMENT);
    }
    fg_cuda_decode_result result = {0};
    if (c->enc)
        s = fg_cuda_compress(c->enc, (void *)a.ptr, a.size, (void *)b.ptr, b.size, c->slot, stream);
    else
        s = fg_cuda_decompress(c->dec, (void *)a.ptr, a.size, (void *)b.ptr, b.size, c->slot,
                               stream);
    if (s == FG_OK) {
        size_t n = c->enc ? sizeof(*written) : sizeof(result);
        void *host = c->enc ? (void *)written : (void *)&result;
        cudaError_t e = stream ? cudaMemcpyAsync(host, c->slot, n, cudaMemcpyDeviceToHost, stream)
                               : cudaMemcpy(host, c->slot, n, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess)
            s = FG_GPU_ERROR;
    }
    // Drain queued work even if the submission or result transfer failed.
    if (stream && cudaStreamSynchronize(stream) != cudaSuccess)
        s = FG_GPU_ERROR;
    if (s == FG_OK && c->dec) {
        s = (fg_status)result.status;
        *written = result.written;
    }
    if (s == FG_OK && *written > b.size)
        s = FG_BAD_DATA;
    return restore(c, old, s);
}
static PyObject *device_buffers(Context *c, PyObject *src, PyObject *dst, PyObject *stream) {
    Array a, b;
    uintptr_t handle;
    if (!parse_array(src, &a, 0) || !parse_array(dst, &b, 1) || !stream_value(stream, &handle))
        return NULL;
    if (stream == Py_None) {
        if (a.stream && b.stream && a.stream != b.stream)
            return invalid("conflicting CUDA streams");
        handle = a.stream ? a.stream : b.stream;
    }
    if (c->enc && a.ptr % 16)
        return invalid("CUDA encoder source must be 16-byte aligned");
    if (b.ptr % 4)
        return invalid("CUDA destination must be 4-byte aligned");
    if (overlap(a.ptr, a.size, b.ptr, b.size))
        return invalid("CUDA source and destination overlap");
    if (c->enc) {
        size_t n = fg_compress_bound(a.size);
        if (!n || b.size < n)
            return fail(FG_NO_SPACE, NULL);
    }
    fg_status s;
    size_t written = 0;
    int bad = 0;
    Py_BEGIN_ALLOW_THREADS
    s = device_call(c, a, b, (cudaStream_t)handle, &written, &bad);
    Py_END_ALLOW_THREADS
    check_context(c, s);
    if (bad)
        return invalid("expected device or managed memory accessible on this CUDA device");
    return s == FG_OK ? PyLong_FromSize_t(written) : fail(s, NULL);
}
#endif
static PyObject *device_into(Context *c, PyObject *args, PyObject *kw) {
#ifdef FG_PY_CUDA_DEVICE_API
    static char *names[] = {"src", "dst", "stream", NULL};
    PyObject *src, *dst, *stream = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "OO|O", names, &src, &dst, &stream) || !begin(c))
        return NULL;
    Py_INCREF(src);
    Py_INCREF(dst);
    PyObject *result = device_buffers(c, src, dst, stream);
    Py_DECREF(dst);
    Py_DECREF(src);
    c->busy = 0;
    return result;
#else
    return fail(FG_UNSUPPORTED, NULL);
#endif
}

#ifdef FG_PY_CUDA_DEVICE_API
typedef struct {
    uintptr_t start;
    uintptr_t end;
} BatchInterval;

static int cmp_batch_interval(const void *lhs, const void *rhs) {
    const BatchInterval *a = (const BatchInterval *)lhs;
    const BatchInterval *b = (const BatchInterval *)rhs;
    if (a->start < b->start) return -1;
    if (a->start > b->start) return 1;
    if (a->end < b->end) return -1;
    if (a->end > b->end) return 1;
    return 0;
}

static int batch_dst_overlaps_src(const BatchInterval *dsts, size_t n, uintptr_t s_start, uintptr_t s_end) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (dsts[mid].end <= s_start)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < n && dsts[lo].start < s_end;
}

static PyObject *device_batch_into(Context *c, PyObject *args, PyObject *kw) {
    static char *enc_names[] = {"srcs", "dsts", "stream", "max_chunk_bytes", NULL};
    static char *dec_names[] = {"srcs", "dsts", "stream", "lz_only", "max_chunk_bytes", NULL};
    PyObject *srcs_obj = NULL, *dsts_obj = NULL, *stream_obj = Py_None, *max_chunk_obj = NULL;
    int lz_only = 0;
    size_t max_chunk = 0;
    if (c->enc) {
        if (!PyArg_ParseTupleAndKeywords(args, kw, "OO|$OO:compress_batch_into", enc_names,
                                         &srcs_obj, &dsts_obj, &stream_obj, &max_chunk_obj))
            return NULL;
    } else {
        if (!PyArg_ParseTupleAndKeywords(args, kw, "OO|$OpO:decompress_batch_into", dec_names,
                                         &srcs_obj, &dsts_obj, &stream_obj, &lz_only, &max_chunk_obj))
            return NULL;
    }
    if (max_chunk_obj && max_chunk_obj != Py_None) {
        if (!number(max_chunk_obj, &max_chunk)) {
            PyErr_Clear();
            return invalid("max_chunk_bytes must be a non-negative integer");
        }
    }
    uintptr_t handle = 0;
    if (!stream_value(stream_obj, &handle))
        return NULL;
    PyObject *srcs_seq = PySequence_Tuple(srcs_obj);
    if (!srcs_seq)
        return NULL;
    PyObject *dsts_seq = PySequence_Tuple(dsts_obj);
    if (!dsts_seq) {
        Py_DECREF(srcs_seq);
        return NULL;
    }
    Py_ssize_t n = PyTuple_GET_SIZE(srcs_seq);
    if (n != PyTuple_GET_SIZE(dsts_seq)) {
        Py_DECREF(srcs_seq);
        Py_DECREF(dsts_seq);
        return invalid("srcs and dsts must have the same length");
    }
    if (!begin(c)) {
        Py_DECREF(srcs_seq);
        Py_DECREF(dsts_seq);
        return NULL;
    }
    if (n == 0) {
        c->busy = 0;
        Py_DECREF(srcs_seq);
        Py_DECREF(dsts_seq);
        return PyList_New(0);
    }

    size_t count = (size_t)n;
    const void **h_srcs = (const void **)PyMem_Calloc(count, sizeof(void *));
    void **h_dsts = (void **)PyMem_Calloc(count, sizeof(void *));
    size_t *h_ssz = (size_t *)PyMem_Calloc(count, sizeof(size_t));
    size_t *h_dcap = (size_t *)PyMem_Calloc(count, sizeof(size_t));
    size_t *h_written = (size_t *)PyMem_Calloc(count, sizeof(size_t));
    int32_t *h_statuses = (int32_t *)PyMem_Calloc(count, sizeof(int32_t));
    BatchInterval *dst_ivs = (BatchInterval *)PyMem_Calloc(count, sizeof(BatchInterval));
    PyObject *result = NULL;
    if (!h_srcs || !h_dsts || !h_ssz || !h_dcap || !h_written || !h_statuses || !dst_ivs) {
        PyErr_NoMemory();
        goto cleanup_host;
    }

    size_t dst_iv_count = 0;
    for (size_t i = 0; i < count; ++i) {
        Array a, b;
        if (!parse_array(PyTuple_GET_ITEM(srcs_seq, (Py_ssize_t)i), &a, 0) ||
            !parse_array(PyTuple_GET_ITEM(dsts_seq, (Py_ssize_t)i), &b, 1))
            goto cleanup_host;
        if (stream_obj == Py_None) {
            if (a.stream && handle && a.stream != handle) {
                invalid("conflicting CUDA streams across batch items");
                goto cleanup_host;
            }
            if (a.stream) handle = a.stream;
            if (b.stream && handle && b.stream != handle) {
                invalid("conflicting CUDA streams across batch items");
                goto cleanup_host;
            }
            if (b.stream) handle = b.stream;
        }
        if (overlap(a.ptr, a.size, b.ptr, b.size)) {
            invalid("CUDA source and destination overlap");
            goto cleanup_host;
        }
        if (b.size > 0) {
            dst_ivs[dst_iv_count].start = b.ptr;
            dst_ivs[dst_iv_count].end = b.ptr + b.size;
            dst_iv_count++;
        }
        h_srcs[i] = (const void *)a.ptr;
        h_ssz[i] = a.size;
        h_dsts[i] = (void *)b.ptr;
        h_dcap[i] = b.size;
    }
    if (dst_iv_count > 1) {
        qsort(dst_ivs, dst_iv_count, sizeof(BatchInterval), cmp_batch_interval);
        for (size_t i = 1; i < dst_iv_count; ++i) {
            if (dst_ivs[i - 1].end > dst_ivs[i].start) {
                invalid("CUDA batch destinations overlap");
                goto cleanup_host;
            }
        }
    }
    if (dst_iv_count > 0) {
        for (size_t i = 0; i < count; ++i) {
            if (h_ssz[i] > 0) {
                uintptr_t s_start = (uintptr_t)h_srcs[i];
                if (batch_dst_overlaps_src(dst_ivs, dst_iv_count, s_start, s_start + h_ssz[i])) {
                    invalid("CUDA batch source and destination overlap");
                    goto cleanup_host;
                }
            }
        }
    }

    fg_status s = FG_OK;
    int bad_ptr = 0;
    Py_BEGIN_ALLOW_THREADS
    int old = 0;
    s = select_device(c, &old);
    if (s == FG_OK) {
        for (size_t i = 0; i < count; ++i) {
            Array a = {(uintptr_t)h_srcs[i], 0, h_ssz[i]};
            Array b = {(uintptr_t)h_dsts[i], 0, h_dcap[i]};
            if (!accessible(a, c->device) || !accessible(b, c->device)) {
                bad_ptr = 1;
                s = FG_INVALID_ARGUMENT;
                break;
            }
        }
        if (s == FG_OK) {
            const void **d_srcs = NULL;
            void **d_dsts = NULL;
            size_t *d_ssz = NULL, *d_dcap = NULL, *d_written = NULL;
            int32_t *d_statuses = NULL;
            cudaStream_t st = (cudaStream_t)handle;
            cudaError_t e = cudaMalloc((void **)&d_srcs, count * sizeof(void *));
            if (e == cudaSuccess) e = cudaMalloc((void **)&d_dsts, count * sizeof(void *));
            if (e == cudaSuccess) e = cudaMalloc((void **)&d_ssz, count * sizeof(size_t));
            if (e == cudaSuccess) e = cudaMalloc((void **)&d_dcap, count * sizeof(size_t));
            if (e == cudaSuccess) e = cudaMalloc((void **)&d_written, count * sizeof(size_t));
            if (e == cudaSuccess) e = cudaMalloc((void **)&d_statuses, count * sizeof(int32_t));
            int queued = 0;
            if (e == cudaSuccess) {
                e = cudaMemcpyAsync(d_srcs, h_srcs, count * sizeof(void *), cudaMemcpyHostToDevice, st);
                if (e == cudaSuccess) queued = 1;
            }
            if (e == cudaSuccess) e = cudaMemcpyAsync(d_dsts, h_dsts, count * sizeof(void *), cudaMemcpyHostToDevice, st);
            if (e == cudaSuccess) e = cudaMemcpyAsync(d_ssz, h_ssz, count * sizeof(size_t), cudaMemcpyHostToDevice, st);
            if (e == cudaSuccess) e = cudaMemcpyAsync(d_dcap, h_dcap, count * sizeof(size_t), cudaMemcpyHostToDevice, st);
            if (e != cudaSuccess) {
                if (queued) (void)cudaStreamSynchronize(st);
                s = e == cudaErrorMemoryAllocation ? FG_NO_MEMORY : FG_GPU_ERROR;
            } else {
                fg_cuda_batch_options opts = {
                    (uint32_t)sizeof(fg_cuda_batch_options),
                    (!c->enc && lz_only) ? (uint32_t)FG_CUDA_BATCH_LZ_ONLY : 0u,
                    (size_t)max_chunk
                };
                if (c->enc) {
                    s = fg_cuda_compress_batch(c->enc, d_srcs, d_ssz, d_dsts, d_dcap,
                                               d_written, d_statuses, count, &opts, st);
                } else {
                    s = fg_cuda_decompress_batch(c->dec, d_srcs, d_ssz, d_dsts, d_dcap,
                                                 d_written, d_statuses, count, &opts, st);
                }
                if (s == FG_OK) {
                    e = cudaMemcpyAsync(h_written, d_written, count * sizeof(size_t), cudaMemcpyDeviceToHost, st);
                    if (e == cudaSuccess)
                        e = cudaMemcpyAsync(h_statuses, d_statuses, count * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                    if (e == cudaSuccess) {
                        e = cudaStreamSynchronize(st);
                        queued = 0;
                    }
                    if (e != cudaSuccess)
                        s = FG_GPU_ERROR;
                }
                if (queued) (void)cudaStreamSynchronize(st);
            }
            if (d_statuses) cudaFree(d_statuses);
            if (d_written) cudaFree(d_written);
            if (d_dcap) cudaFree(d_dcap);
            if (d_ssz) cudaFree(d_ssz);
            if (d_dsts) cudaFree(d_dsts);
            if (d_srcs) cudaFree(d_srcs);
        }
        s = restore(c, old, s);
    }
    Py_END_ALLOW_THREADS

    check_context(c, s);
    if (bad_ptr) {
        invalid("expected device or managed memory accessible on this CUDA device");
        goto cleanup_host;
    }
    if (s != FG_OK) {
        fail(s, NULL);
        goto cleanup_host;
    }
    for (size_t i = 0; i < count; ++i) {
        if (h_statuses[i] != FG_OK) {
            fail((fg_status)h_statuses[i], NULL);
            goto cleanup_host;
        }
    }
    result = PyList_New((Py_ssize_t)count);
    if (result) {
        for (size_t i = 0; i < count; ++i) {
            PyObject *v = PyLong_FromSize_t(h_written[i]);
            if (!v) {
                Py_CLEAR(result);
                break;
            }
            PyList_SET_ITEM(result, (Py_ssize_t)i, v);
        }
    }
cleanup_host:
    c->busy = 0;
    PyMem_Free(dst_ivs);
    PyMem_Free(h_statuses);
    PyMem_Free(h_written);
    PyMem_Free(h_dcap);
    PyMem_Free(h_ssz);
    PyMem_Free(h_dsts);
    PyMem_Free(h_srcs);
    Py_DECREF(dsts_seq);
    Py_DECREF(srcs_seq);
    return result;
}
#endif

static PyObject *device_batch_entry(Context *c, PyObject *args, PyObject *kw) {
#ifdef FG_PY_CUDA_DEVICE_API
    return device_batch_into(c, args, kw);
#else
    return fail(FG_UNSUPPORTED, NULL);
#endif
}

typedef struct {
    PyObject *read_fn;
    PyObject *write_fn;
    PyObject *exc_type;
    PyObject *exc_val;
    PyObject *exc_tb;
    int py_error;
    int write_is_file;
} PyStreamIO;

static void stream_capture_pyerr(PyStreamIO *io) {
    if (!io->py_error) {
        io->py_error = 1;
        PyErr_Fetch(&io->exc_type, &io->exc_val, &io->exc_tb);
    } else {
        PyErr_Clear();
    }
}

static PyObject *stream_restore_pyerr(PyStreamIO *io) {
    if (io->exc_type) {
        PyErr_Restore(io->exc_type, io->exc_val, io->exc_tb);
        io->exc_type = io->exc_val = io->exc_tb = NULL;
    } else {
        PyErr_SetString(PyExc_RuntimeError, "stream callback failed");
    }
    return NULL;
}

static fg_status py_read_cb(void *user, void *dst, size_t capacity, size_t *got) {
    PyStreamIO *io = (PyStreamIO *)user;
    *got = 0;
    PyGILState_STATE gstate = PyGILState_Ensure();
    PyObject *chunk = PyObject_CallFunction(io->read_fn, "n", (Py_ssize_t)capacity);
    if (!chunk) {
        stream_capture_pyerr(io);
        PyGILState_Release(gstate);
        return FG_IO_ERROR;
    }
    Py_buffer view = {0};
    if (PyObject_GetBuffer(chunk, &view, PyBUF_C_CONTIGUOUS) < 0) {
        Py_DECREF(chunk);
        stream_capture_pyerr(io);
        PyGILState_Release(gstate);
        return FG_IO_ERROR;
    }
    if ((size_t)view.len > capacity) {
        PyBuffer_Release(&view);
        Py_DECREF(chunk);
        PyErr_SetString(PyExc_ValueError, "reader returned more bytes than requested");
        stream_capture_pyerr(io);
        PyGILState_Release(gstate);
        return FG_IO_ERROR;
    }
    if (view.len > 0)
        memcpy(dst, view.buf, (size_t)view.len);
    *got = (size_t)view.len;
    PyBuffer_Release(&view);
    Py_DECREF(chunk);
    PyGILState_Release(gstate);
    return FG_OK;
}

static fg_status py_write_cb(void *user, const void *src, size_t size) {
    PyStreamIO *io = (PyStreamIO *)user;
    if (!size)
        return FG_OK;
    PyGILState_STATE gstate = PyGILState_Ensure();
    const char *p = (const char *)src;
    size_t remaining = size;
    while (remaining > 0) {
        PyObject *chunk = PyBytes_FromStringAndSize(p, (Py_ssize_t)remaining);
        if (!chunk) {
            stream_capture_pyerr(io);
            PyGILState_Release(gstate);
            return FG_IO_ERROR;
        }
        PyObject *res = PyObject_CallOneArg(io->write_fn, chunk);
        Py_DECREF(chunk);
        if (!res) {
            stream_capture_pyerr(io);
            PyGILState_Release(gstate);
            return FG_IO_ERROR;
        }
        if (res == Py_None) {
            Py_DECREF(res);
            if (io->write_is_file) {
                PyErr_SetString(PyExc_BlockingIOError,
                                "stream writer returned None (non-blocking write not supported)");
                stream_capture_pyerr(io);
                PyGILState_Release(gstate);
                return FG_IO_ERROR;
            }
            break;
        }
        if (PyLong_Check(res) && !PyBool_Check(res)) {
            Py_ssize_t wrote = PyLong_AsSsize_t(res);
            Py_DECREF(res);
            if (PyErr_Occurred() || wrote <= 0 || (size_t)wrote > remaining) {
                if (!PyErr_Occurred())
                    PyErr_SetString(PyExc_OSError, "short or invalid write from stream writer");
                stream_capture_pyerr(io);
                PyGILState_Release(gstate);
                return FG_IO_ERROR;
            }
            p += (size_t)wrote;
            remaining -= (size_t)wrote;
        } else {
            Py_DECREF(res);
            PyErr_SetString(PyExc_TypeError,
                            io->write_is_file
                                ? "stream writer write() must return an integer byte count"
                                : "stream writer callback must return None or an integer byte count");
            stream_capture_pyerr(io);
            PyGILState_Release(gstate);
            return FG_IO_ERROR;
        }
    }
    PyGILState_Release(gstate);
    return FG_OK;
}

static PyObject *resolve_callable(PyObject *obj, const char *attr, int *from_attr) {
    if (PyCallable_Check(obj)) {
        if (from_attr) *from_attr = 0;
        Py_INCREF(obj);
        return obj;
    }
    PyObject *fn = PyObject_GetAttrString(obj, attr);
    if (!fn)
        return NULL;
    if (!PyCallable_Check(fn)) {
        Py_DECREF(fn);
        PyErr_Format(PyExc_TypeError, "object.%s is not callable", attr);
        return NULL;
    }
    if (from_attr) *from_attr = 1;
    return fn;
}

static int stream_open(Context *c, PyObject *r_obj, PyObject *w_obj, PyStreamIO *io) {
    int write_is_file = 0;
    PyObject *r_fn = resolve_callable(r_obj, "read", NULL);
    if (!r_fn) return 0;
    PyObject *w_fn = resolve_callable(w_obj, "write", &write_is_file);
    if (!w_fn) { Py_DECREF(r_fn); return 0; }
    if (c && !begin(c)) { Py_DECREF(r_fn); Py_DECREF(w_fn); return 0; }
    *io = (PyStreamIO){r_fn, w_fn, NULL, NULL, NULL, 0, write_is_file};
    return 1;
}

static PyObject *stream_finish(Context *c, PyStreamIO *io, fg_status s, int use_context_error) {
    if (c) c->busy = 0;
    Py_DECREF(io->read_fn);
    Py_DECREF(io->write_fn);
    if (io->py_error)
        return stream_restore_pyerr(io);
    if (s != FG_OK)
        return use_context_error ? fail_context(c, s) : fail(s, NULL);
    Py_RETURN_NONE;
}

static PyObject *py_compress_stream(Context *c, PyObject *args, PyObject *kw) {
    static char *names[] = {"reader", "writer", "checked", "pipelined", NULL};
    PyObject *r_obj = NULL, *w_obj = NULL;
    int checked = 0, pipelined = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "OO|$pp:compress_stream", names,
                                     &r_obj, &w_obj, &checked, &pipelined))
        return NULL;
    PyStreamIO io;
    if (!stream_open(c, r_obj, w_obj, &io)) return NULL;

    fg_status s;
    Py_BEGIN_ALLOW_THREADS
    s = c->host ? FG_OK : open_host(c);
    if (s == FG_OK) {
        if (checked)
            s = fg_compress_stream_checked(c->host, py_read_cb, py_write_cb, &io, pipelined);
        else if (pipelined)
            s = fg_compress_stream_pipelined(c->host, py_read_cb, py_write_cb, &io);
        else
            s = fg_compress_stream(c->host, py_read_cb, py_write_cb, &io);
    }
    Py_END_ALLOW_THREADS
    return stream_finish(c, &io, s, 1);
}

static PyObject *py_decompress_stream_impl(Context *c, PyObject *args, PyObject *kw) {
    static char *names[] = {"reader", "writer", "pipelined", NULL};
    PyObject *r_obj = NULL, *w_obj = NULL;
    int pipelined = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "OO|$p:decompress_stream", names,
                                     &r_obj, &w_obj, &pipelined))
        return NULL;
    PyStreamIO io;
    if (!stream_open(c, r_obj, w_obj, &io)) return NULL;

    fg_status s;
    fg_backend backend = FG_BACKEND_NONE;
    Py_BEGIN_ALLOW_THREADS
#ifdef FG_PY_CUDA_DEVICE_API
    if (c && c->dec) {
        int old = 0;
        s = select_device(c, &old);
        if (s == FG_OK) {
            s = fg_cuda_decompress_stream(c->dec, py_read_cb, py_write_cb, &io, &backend);
            s = restore(c, old, s);
        }
    } else
#endif
    if (c && c->host_dec) {
        s = fg_decoder_decompress_stream(c->host_dec, py_read_cb, py_write_cb, &io, pipelined);
    } else if (pipelined) {
        s = fg_decompress_stream_pipelined(py_read_cb, py_write_cb, &io);
    } else {
        s = fg_decompress_stream(py_read_cb, py_write_cb, &io);
    }
    Py_END_ALLOW_THREADS
    if (c && !c->host_dec) {
        check_context(c, s);
        if (s == FG_OK) c->backend = backend;
    }
    return stream_finish(c, &io, s, 0);
}

static PyObject *mod_decompress_stream(PyObject *m, PyObject *args, PyObject *kw) {
    return py_decompress_stream_impl(NULL, args, kw);
}

static PyObject *py_set_thread_limit(PyObject *m, PyObject *arg) {
    unsigned long v = PyLong_AsUnsignedLong(arg);
    if (PyErr_Occurred()) return NULL;
    if (v > 256ul) return fail(FG_INVALID_ARGUMENT, "thread limit exceeds maximum of 256");
    fg_status s = fg_set_thread_limit((unsigned)v);
    if (s != FG_OK) return fail(s, NULL);
    Py_RETURN_NONE;
}
static PyObject *py_get_thread_limit(PyObject *m, PyObject *ignored) {
    return PyLong_FromUnsignedLong(fg_get_thread_limit());
}
static PyObject *py_set_decode_memory_limit(PyObject *m, PyObject *arg) {
    unsigned long long v = PyLong_AsUnsignedLongLong(arg);
    if (PyErr_Occurred()) return NULL;
    fg_status s = fg_set_decode_memory_limit((uint64_t)v);
    if (s != FG_OK) return fail(s, NULL);
    Py_RETURN_NONE;
}
static PyObject *py_get_decode_memory_limit(PyObject *m, PyObject *ignored) {
    return PyLong_FromUnsignedLongLong(fg_get_decode_memory_limit());
}
static PyObject *py_set_vram_limit(PyObject *m, PyObject *arg) {
    unsigned long long v = PyLong_AsUnsignedLongLong(arg);
    if (PyErr_Occurred()) return NULL;
    fg_status s = fg_set_vram_limit((uint64_t)v);
    if (s != FG_OK) return fail(s, NULL);
    Py_RETURN_NONE;
}
static PyObject *py_get_vram_limit(PyObject *m, PyObject *ignored) {
    return PyLong_FromUnsignedLongLong(fg_get_vram_limit());
}

static PyObject *build_features(PyObject *m, PyObject *ignored) {
    return PyLong_FromUnsignedLong(fg_build_features());
}

// Keep each exporter alive through the GIL-free call. Unknown-size frames
// bypass the native arrays but retain their place in the result.
enum { batch_size = 256 };
typedef struct {
    Py_buffer views[batch_size];
    PyObject *outputs[batch_size];
    const void *srcs[batch_size];
    void *dsts[batch_size];
    size_t sizes[batch_size], capacities[batch_size], written[batch_size], indices[batch_size];
} HostBatch;

static PyObject *host_batch(Context *c, int encode, PyObject *items, int checked, size_t limit) {
    PyObject *it = PyObject_GetIter(items);
    if (!it)
        return NULL;
    PyObject *result = PyList_New(0);
    HostBatch *b = PyMem_Calloc(1, sizeof(*b));
    if (!b)
        PyErr_NoMemory();
    if (!b || !result)
        goto error;
    for (;;) {
        size_t n = 0, count = 0, batch_bytes = 0;
        fg_status s = FG_OK;
        for (; n < batch_size; ++n) {
            PyObject *item = PyIter_Next(it);
            if (!item) {
                if (PyErr_Occurred())
                    goto error;
                break;
            }
            Py_buffer *view = &b->views[n];
            int rc = PyObject_GetBuffer(item, view, PyBUF_C_CONTIGUOUS);
            Py_DECREF(item);
            if (rc < 0)
                goto error;
            size_t cap;
            if (encode) {
                cap = bound(view->len, checked);
                if (!cap || cap > PY_SSIZE_T_MAX) {
                    PyErr_SetString(PyExc_OverflowError, "compression bound exceeds Python bytes limit");
                    goto error;
                }
                batch_bytes += (size_t)view->len;
            } else {
                fg_frame_info info;
                s = inspect_buffer(view, &info);
                if (s != FG_OK) {
                    fail(s, NULL);
                    goto error;
                }
                if (!(info.flags & FG_FRAME_SIZE_KNOWN)) {
                    b->outputs[n] = stream_decode(c, view, limit);
                    if (!b->outputs[n])
                        goto error;
                    continue;
                }
                if (info.decoded_size > limit) {
                    fail(FG_NO_SPACE, "decoded size exceeds output limit");
                    goto error;
                }
                cap = (size_t)info.decoded_size;
            }
            b->outputs[n] = PyBytes_FromStringAndSize(NULL, cap);
            if (!b->outputs[n])
                goto error;
            b->indices[count] = n;
            b->srcs[count] = view->buf;
            b->sizes[count] = view->len;
            b->dsts[count] = PyBytes_AS_STRING(b->outputs[n]);
            b->capacities[count++] = cap;
        }
        if (count) {
            Py_BEGIN_ALLOW_THREADS
            if (encode) {
                if (!c->host && c->backend == FG_BACKEND_AUTO && n < batch_size &&
                    batch_bytes < (256u << 10))
                    c->backend = FG_BACKEND_CPU;
                if (!c->host)
                    s = open_host(c);
                if (s == FG_OK)
                    s = fg_compress_batch(c->host, b->srcs, b->sizes, b->dsts, b->capacities,
                                          b->written, NULL, count, checked);
            } else if (c && c->host_dec) {
                s = fg_decoder_decompress_batch(c->host_dec, b->srcs, b->sizes, b->dsts,
                                                b->capacities, b->written, NULL, count);
            } else {
                s = fg_decompress_batch(b->srcs, b->sizes, b->dsts, b->capacities,
                                        b->written, NULL, count);
            }
            Py_END_ALLOW_THREADS
            if (s != FG_OK) {
                fail_context(encode ? c : NULL, s);
                goto error;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            size_t len = b->written[i];
            if (len > b->capacities[i] || (!encode && len != b->capacities[i])) {
                fail(FG_BAD_DATA, "inconsistent output length");
                goto error;
            }
            if (len != b->capacities[i] && _PyBytes_Resize(&b->outputs[b->indices[i]], len) < 0)
                goto error;
        }
        for (size_t i = 0; i < n; ++i) {
            PyBuffer_Release(&b->views[i]);
            if (PyList_Append(result, b->outputs[i]) < 0)
                goto error;
            Py_CLEAR(b->outputs[i]);
        }
        if (n < batch_size)
            break;
    }
    Py_DECREF(it);
    PyMem_Free(b);
    return result;
error:
    if (b) {
        for (size_t i = 0; i < batch_size; ++i) {
            if (b->views[i].obj)
                PyBuffer_Release(&b->views[i]);
            Py_XDECREF(b->outputs[i]);
        }
        PyMem_Free(b);
    }
    Py_XDECREF(result);
    Py_DECREF(it);
    return NULL;
}

static PyObject *compress_batch(PyObject *m, PyObject *args, PyObject *kw) {
    static char *names[] = {"items", "level", "backend", "device", "checked", NULL};
    PyObject *items;
    const char *level = "high", *backend = "auto";
    int device = -1, checked = 0;
    Context temp = {0};
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O|$ssip:compress_batch", names, &items, &level,
                                     &backend, &device, &checked) ||
        !options(&temp, level, backend, device, 1))
        return NULL;
    PyObject *result = host_batch(&temp, 1, items, checked, 0);
    Py_BEGIN_ALLOW_THREADS
    release(&temp);
    Py_END_ALLOW_THREADS
    return result;
}

static PyObject *reuse_batch(Context *c, PyObject *args, PyObject *kw) {
    static char *names[] = {"items", "checked", NULL};
    PyObject *items;
    int checked = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O|$p:compress_batch", names, &items, &checked) ||
        !begin(c))
        return NULL;
    PyObject *result = host_batch(c, 1, items, checked, 0);
    c->busy = 0;
    return result;
}

static PyObject *decompress_batch(PyObject *m, PyObject *args, PyObject *kw) {
    static char *names[] = {"items", "max_output_size", NULL};
    PyObject *items, *maximum = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O|$O:decompress_batch", names, &items, &maximum))
        return NULL;
    size_t limit = maximum == Py_None ? PY_SSIZE_T_MAX : PyLong_AsSize_t(maximum);
    if (PyErr_Occurred())
        return NULL;
    return host_batch(NULL, 0, items, 0, limit > PY_SSIZE_T_MAX ? PY_SSIZE_T_MAX : limit);
}

static PyObject *reuse_decode_batch(Context *c, PyObject *args, PyObject *kw) {
    static char *names[] = {"items", "max_output_size", NULL};
    PyObject *items, *maximum = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O|$O:decompress_batch", names, &items, &maximum))
        return NULL;
    size_t limit = maximum == Py_None ? PY_SSIZE_T_MAX : PyLong_AsSize_t(maximum);
    if (PyErr_Occurred() || !begin(c))
        return NULL;
    PyObject *result = host_batch(c, 0, items, 0, limit > PY_SSIZE_T_MAX ? PY_SSIZE_T_MAX : limit);
    c->busy = 0;
    return result;
}

static PyObject *trim(Context *c, PyObject *ignored) {
    if (!begin(c))
        return NULL;
    fg_status s = FG_UNSUPPORTED;
    Py_BEGIN_ALLOW_THREADS
    if (c->host) {
        s = fg_encoder_trim(c->host);
    } else if (c->host_dec) {
        s = fg_decoder_trim(c->host_dec);
    }
#ifdef FG_PY_CUDA_DEVICE_API
    else if (c->enc || c->dec) {
        int old;
        s = select_device(c, &old);
        if (s == FG_OK) {
            s = c->enc ? fg_cuda_encoder_trim(c->enc) : fg_cuda_decoder_trim(c->dec);
            s = restore(c, old, s);
        }
    }
#endif
    Py_END_ALLOW_THREADS
    if (!c->host && !c->host_dec)
        check_context(c, s);
    c->busy = 0;
    if (s != FG_OK)
        return fail(s, NULL);
    Py_RETURN_NONE;
}

#define WRAPPER(name, fn, ctx, into)                                                               \
    static PyObject *name(PyObject *self, PyObject *a, PyObject *kw) {                             \
        return fn(ctx, a, kw, into);                                                               \
    }
WRAPPER(compress, compress_args, NULL, 0)
WRAPPER(compress_into, compress_args, NULL, 1)
WRAPPER(decompress, decode_args, NULL, 0)
WRAPPER(decompress_into, decode_args, NULL, 1)
WRAPPER(reuse, compress_args, (Context *)self, 0)
WRAPPER(reuse_into, compress_args, (Context *)self, 1)
WRAPPER(host_decode, decode_args, (Context *)self, 0)
WRAPPER(host_into, decode_args, (Context *)self, 1)

#define METHOD(name, fn, doc) {name, (PyCFunction)(void (*)(void))fn, METH_VARARGS | METH_KEYWORDS, doc}
#define COMMON                                                                                     \
    {"close", (PyCFunction)close_context, METH_NOARGS, "Release codec resources."},                \
        {"__enter__", (PyCFunction)enter, METH_NOARGS, NULL}, {                                    \
        "__exit__", (PyCFunction)close_context, METH_VARARGS, NULL                                 \
    }
static PyMethodDef functions[] = {
    {"build_features", build_features, METH_NOARGS,
     "Return the FG_FEATURE_* bitmask compiled into the linked codec."},
    METHOD("inspect", inspect_frame,
           "inspect(data) -> dict\n\nValidate framing and any outer checksum without decoding."),
    METHOD("compress_bound", compress_bound,
           "compress_bound(size, checked=False) -> int\n\n"
           "Return the worst-case compressed frame size in bytes."),
    METHOD("compress", compress,
           "compress(data, level='high', backend='auto', device=-1, checked=False) -> bytes\n\n"
           "Compress a C-contiguous host buffer. With backend='auto', inputs under 256 KiB "
           "use CPU directly."),
    METHOD("compress_batch", compress_batch,
           "compress_batch(items, *, level='high', backend='auto', device=-1, checked=False) "
           "-> list[bytes]\n\nCompress an iterable of C-contiguous host buffers in one batch."),
    METHOD("compress_into", compress_into,
           "compress_into(src, dst, level='high', backend='auto', device=-1, checked=False) "
           "-> int\n\nCompress src into writable buffer dst and return bytes written."),
    METHOD("decompress", decompress,
           "decompress(data, max_output_size=None) -> bytes\n\n"
           "Decompress a Fulgur frame (FULG, FBW, or FGIC) on the host."),
    METHOD("decompress_batch", decompress_batch,
           "decompress_batch(items, *, max_output_size=None) -> list[bytes]\n\n"
           "Decompress an iterable of Fulgur frames on the host in one batch."),
    METHOD("decompress_into", decompress_into,
           "decompress_into(src, dst) -> int\n\n"
           "Decompress a Fulgur frame into writable buffer dst and return bytes written."),
    METHOD("decompress_stream", mod_decompress_stream,
           "decompress_stream(reader, writer, *, pipelined=True) -> None\n\n"
           "Stream-decompress from a file-like reader/callable into a writer."),
    {"set_thread_limit", py_set_thread_limit, METH_O,
     "set_thread_limit(threads: int) -> None\n\nCap internal CPU worker threads (0 = auto)."},
    {"get_thread_limit", py_get_thread_limit, METH_NOARGS,
     "get_thread_limit() -> int\n\nReturn the effective CPU worker thread limit."},
    {"set_decode_memory_limit", py_set_decode_memory_limit, METH_O,
     "set_decode_memory_limit(bytes: int) -> None\n\nSet decode host RAM limit in bytes (0 = unlimited)."},
    {"get_decode_memory_limit", py_get_decode_memory_limit, METH_NOARGS,
     "get_decode_memory_limit() -> int\n\nReturn the decode host RAM limit in bytes."},
    {"set_vram_limit", py_set_vram_limit, METH_O,
     "set_vram_limit(bytes: int) -> None\n\nSet CUDA workspace VRAM limit in bytes (0 = auto)."},
    {"get_vram_limit", py_get_vram_limit, METH_NOARGS,
     "get_vram_limit() -> int\n\nReturn the CUDA workspace VRAM limit in bytes."},
    {NULL}};
static PyMethodDef encoder_methods[] = {
    COMMON,
    {"trim", (PyCFunction)trim, METH_NOARGS,
     "Release idle host and GPU staging/scratch workspaces."},
    METHOD("compress", reuse, "compress(data, checked=False) -> bytes\n\nCompress a buffer."),
    METHOD("compress_batch", reuse_batch,
           "compress_batch(items, *, checked=False) -> list[bytes]\n\n"
           "Compress an iterable of buffers in one batch."),
    METHOD("compress_into", reuse_into,
           "compress_into(src, dst, checked=False) -> int\n\n"
           "Compress src into writable buffer dst and return bytes written."),
    METHOD("compress_stream", py_compress_stream,
           "compress_stream(reader, writer, *, checked=False, pipelined=True) -> None\n\n"
           "Stream-compress from a file-like reader/callable into a writer."),
    {NULL}};
static PyMethodDef decoder_methods[] = {
    COMMON,
    {"trim", (PyCFunction)trim, METH_NOARGS,
     "Release idle decoder worker threads."},
    METHOD("decompress", host_decode,
           "decompress(data, max_output_size=None) -> bytes\n\n"
           "Decompress a Fulgur frame on the host."),
    METHOD("decompress_into", host_into,
           "decompress_into(src, dst) -> int\n\n"
           "Decompress a Fulgur frame into writable buffer dst and return bytes written."),
    METHOD("decompress_batch", reuse_decode_batch,
           "decompress_batch(items, *, max_output_size=None) -> list[bytes]\n\n"
           "Decompress an iterable of Fulgur frames on the host in one batch."),
    METHOD("decompress_stream", py_decompress_stream_impl,
           "decompress_stream(reader, writer, *, pipelined=True) -> None\n\n"
           "Stream-decompress from a file-like reader/callable into a writer."),
    {NULL}};
#define CUDA_COMMON                                                                                \
    COMMON, {"trim", (PyCFunction)trim, METH_NOARGS,                                               \
             "Release idle GPU staging and scratch workspaces."}
static PyMethodDef cuda_encoder_methods[] = {
    CUDA_COMMON,
    METHOD("compress_into", device_into,
           "compress_into(src, dst, stream=None) -> int\n\n"
           "Compress a GPU array into a GPU destination array and return bytes written."),
    METHOD("compress_batch_into", device_batch_entry,
           "compress_batch_into(srcs, dsts, *, stream=None, max_chunk_bytes=0) -> list[int]\n\n"
           "Compress a sequence of GPU arrays into GPU destinations in one batched call."),
    {NULL}};
static PyMethodDef cuda_decoder_methods[] = {
    CUDA_COMMON,
    METHOD("decompress_into", device_into,
           "decompress_into(src, dst, stream=None) -> int\n\n"
           "Decompress a GPU frame array into a GPU destination array and return bytes written."),
    METHOD("decompress_batch_into", device_batch_entry,
           "decompress_batch_into(srcs, dsts, *, stream=None, lz_only=False, max_chunk_bytes=0) -> list[int]\n\n"
           "Decompress a sequence of GPU frame arrays into GPU destinations in one batched call."),
    METHOD("decompress_host", host_decode,
           "decompress_host(data, max_output_size=None) -> bytes\n\n"
           "Decompress a host frame buffer using the GPU decoder with CPU fallback."),
    METHOD("decompress_host_into", host_into,
           "decompress_host_into(src, dst) -> int\n\n"
           "Decompress a host frame buffer into writable buffer dst using the GPU decoder."),
    METHOD("decompress_stream", py_decompress_stream_impl,
           "decompress_stream(reader, writer, *, pipelined=True) -> None\n\n"
           "Stream-decompress from a file-like reader/callable using the GPU decoder."),
    {NULL}};
#define PROP(name, fn) {name, (getter)fn, NULL, NULL, NULL}
static PyGetSetDef encoder_props[] = {
    PROP("closed", closed), PROP("level", level_name), PROP("backend", backend_name), {NULL}};
static PyGetSetDef decoder_props[] = {PROP("closed", closed), {NULL}};
static PyGetSetDef cuda_encoder_props[] = {PROP("closed", closed),
                                           PROP("level", level_name),
                                           PROP("device", device_id),
                                           PROP("queues", queue_count),
                                           {NULL}};
static PyGetSetDef cuda_decoder_props[] = {
    PROP("closed", closed), PROP("device", device_id), PROP("last_backend", backend_name), {NULL}};
#define TYPE(name, doc, methods, props)                                                            \
    {PyVarObject_HEAD_INIT(NULL, 0) .tp_name = "fulgur." name,                                     \
     .tp_basicsize = sizeof(Context),                                                              \
     .tp_dealloc = (destructor)destroy,                                                            \
     .tp_flags = Py_TPFLAGS_DEFAULT,                                                               \
     .tp_doc = doc,                                                                                \
     .tp_methods = methods,                                                                        \
     .tp_getset = props,                                                                           \
     .tp_new = create}
static PyTypeObject Encoder = TYPE(
    "Encoder",
    "Encoder(level='high', backend='auto', device=-1)\n\n"
    "Reusable host-buffer encoder context keeping its backend and workspaces across calls.",
    encoder_methods, encoder_props);
static PyTypeObject Decoder = TYPE(
    "Decoder",
    "Decoder()\n\n"
    "Reusable portable host-buffer decoder context keeping a worker pool across calls.",
    decoder_methods, decoder_props);
static PyTypeObject CudaEncoder = TYPE(
    "CudaEncoder",
    "CudaEncoder(level='high', device=0, queues=1)\n\n"
    "Device-resident CUDA encoder operating on __cuda_array_interface__ buffers.",
    cuda_encoder_methods, cuda_encoder_props);
static PyTypeObject CudaDecoder = TYPE(
    "CudaDecoder",
    "CudaDecoder(device=0)\n\n"
    "CUDA decoder for __cuda_array_interface__ device buffers and GPU-accelerated host decoding.",
    cuda_decoder_methods, cuda_decoder_props);
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, .m_name = "_fulgur", .m_size = -1,
                                    .m_methods = functions};

static int add_ref(PyObject *m, const char *name, PyObject *obj) {
    Py_INCREF(obj);
    if (PyModule_AddObject(m, name, obj) < 0) {
        Py_DECREF(obj);
        return -1;
    }
    return 0;
}
PyMODINIT_FUNC PyInit__fulgur(void) {
    PyObject *m = PyModule_Create(&module);
    if (!m)
        return NULL;
#ifdef FG_PY_CUDA_DEVICE_API
    if (PyModule_AddIntConstant(m, "_device_api", 1) < 0)
        goto error;
#else
    if (PyModule_AddIntConstant(m, "_device_api", 0) < 0)
        goto error;
#endif
    if (!Error)
        Error = PyErr_NewException("fulgur.FulgurError", NULL, NULL);
    if (!Error || add_ref(m, "FulgurError", Error) < 0 ||
        PyModule_AddStringConstant(m, "__version__", fg_version_string()) < 0)
        goto error;
#define REGISTER(t)                                                                                \
    if (PyType_Ready(&t) < 0 || add_ref(m, #t, (PyObject *)&t) < 0)                                \
    goto error
    REGISTER(Encoder);
    REGISTER(Decoder);
    REGISTER(CudaEncoder);
    REGISTER(CudaDecoder);
#define CONSTANT(v)                                                                                \
    if (PyModule_AddIntConstant(m, #v, v) < 0)                                                     \
    goto error
    CONSTANT(FG_BACKEND_AUTO);
    CONSTANT(FG_BACKEND_CPU);
    CONSTANT(FG_BACKEND_CUDA);
    CONSTANT(FG_BACKEND_NONE);
    CONSTANT(FG_BAD_DATA);
    CONSTANT(FG_DEFAULT);
    CONSTANT(FG_LZ);
    CONSTANT(FG_FAST);
    CONSTANT(FG_FEATURE_CUDA);
    CONSTANT(FG_FEATURE_CUDA_DEVICE_API);
    CONSTANT(FG_FEATURE_CUDA_EXTREME);
    CONSTANT(FG_FORMAT_FBW);
    CONSTANT(FG_FORMAT_FGAR);
    CONSTANT(FG_FORMAT_FULG);
    CONSTANT(FG_FORMAT_UNKNOWN);
    CONSTANT(FG_FRAME_CHECKED);
    CONSTANT(FG_FRAME_SIZE_KNOWN);
    CONSTANT(FG_GPU_ERROR);
    CONSTANT(FG_HIGH);
    CONSTANT(FG_INVALID_ARGUMENT);
    CONSTANT(FG_IO_ERROR);
    CONSTANT(FG_EXTREME);
    CONSTANT(FG_NO_MEMORY);
    CONSTANT(FG_NO_SPACE);
    CONSTANT(FG_OK);
    CONSTANT(FG_UNSUPPORTED);
    return m;
error:
    Py_DECREF(m);
    return NULL;
}
