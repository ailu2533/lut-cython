# cython: boundscheck=False, wraparound=False, cdivision=True, nonecheck=False
import numpy as np
cimport numpy as np


def apply_lut(np.ndarray[np.float32_t, ndim=3] img,
              np.ndarray[np.float32_t, ndim=4] table,
              np.ndarray[np.float32_t, ndim=1] domain_min,
              np.ndarray[np.float32_t, ndim=1] domain_max):
    cdef int h = img.shape[0]
    cdef int w = img.shape[1]
    cdef int size = table.shape[0]
    cdef float scale = size - 1.0
    cdef float inv0 = 1.0 / (domain_max[0] - domain_min[0])
    cdef float inv1 = 1.0 / (domain_max[1] - domain_min[1])
    cdef float inv2 = 1.0 / (domain_max[2] - domain_min[2])

    cdef np.ndarray[np.float32_t, ndim=3] out = np.empty_like(img)
    cdef int y, x
    cdef float r, g, b
    cdef float fr, fg, fb
    cdef int r0, g0, b0, r1, g1, b1
    cdef float dr, dg, db
    cdef float c000r, c000g, c000b
    cdef float c001r, c001g, c001b
    cdef float c010r, c010g, c010b
    cdef float c011r, c011g, c011b
    cdef float c100r, c100g, c100b
    cdef float c101r, c101g, c101b
    cdef float c110r, c110g, c110b
    cdef float c111r, c111g, c111b
    cdef float c00r, c00g, c00b
    cdef float c01r, c01g, c01b
    cdef float c10r, c10g, c10b
    cdef float c11r, c11g, c11b
    cdef float c0r, c0g, c0b
    cdef float c1r, c1g, c1b

    for y in range(h):
        for x in range(w):
            r = (img[y, x, 0] - domain_min[0]) * inv0
            g = (img[y, x, 1] - domain_min[1]) * inv1
            b = (img[y, x, 2] - domain_min[2]) * inv2

            if r < 0.0:
                r = 0.0
            elif r > 1.0:
                r = 1.0
            if g < 0.0:
                g = 0.0
            elif g > 1.0:
                g = 1.0
            if b < 0.0:
                b = 0.0
            elif b > 1.0:
                b = 1.0

            fr = r * scale
            fg = g * scale
            fb = b * scale

            r0 = <int>fr
            g0 = <int>fg
            b0 = <int>fb
            r1 = r0 + 1 if r0 + 1 < size else r0
            g1 = g0 + 1 if g0 + 1 < size else g0
            b1 = b0 + 1 if b0 + 1 < size else b0

            dr = fr - r0
            dg = fg - g0
            db = fb - b0

            c000r = table[r0, g0, b0, 0]
            c000g = table[r0, g0, b0, 1]
            c000b = table[r0, g0, b0, 2]
            c001r = table[r0, g0, b1, 0]
            c001g = table[r0, g0, b1, 1]
            c001b = table[r0, g0, b1, 2]
            c010r = table[r0, g1, b0, 0]
            c010g = table[r0, g1, b0, 1]
            c010b = table[r0, g1, b0, 2]
            c011r = table[r0, g1, b1, 0]
            c011g = table[r0, g1, b1, 1]
            c011b = table[r0, g1, b1, 2]
            c100r = table[r1, g0, b0, 0]
            c100g = table[r1, g0, b0, 1]
            c100b = table[r1, g0, b0, 2]
            c101r = table[r1, g0, b1, 0]
            c101g = table[r1, g0, b1, 1]
            c101b = table[r1, g0, b1, 2]
            c110r = table[r1, g1, b0, 0]
            c110g = table[r1, g1, b0, 1]
            c110b = table[r1, g1, b0, 2]
            c111r = table[r1, g1, b1, 0]
            c111g = table[r1, g1, b1, 1]
            c111b = table[r1, g1, b1, 2]

            c00r = c000r + db * (c001r - c000r)
            c00g = c000g + db * (c001g - c000g)
            c00b = c000b + db * (c001b - c000b)
            c01r = c010r + db * (c011r - c010r)
            c01g = c010g + db * (c011g - c010g)
            c01b = c010b + db * (c011b - c010b)
            c10r = c100r + db * (c101r - c100r)
            c10g = c100g + db * (c101g - c100g)
            c10b = c100b + db * (c101b - c100b)
            c11r = c110r + db * (c111r - c110r)
            c11g = c110g + db * (c111g - c110g)
            c11b = c110b + db * (c111b - c110b)

            c0r = c00r + dg * (c01r - c00r)
            c0g = c00g + dg * (c01g - c00g)
            c0b = c00b + dg * (c01b - c00b)
            c1r = c10r + dg * (c11r - c10r)
            c1g = c10g + dg * (c11g - c10g)
            c1b = c10b + dg * (c11b - c10b)

            out[y, x, 0] = c0r + dr * (c1r - c0r)
            out[y, x, 1] = c0g + dr * (c1g - c0g)
            out[y, x, 2] = c0b + dr * (c1b - c0b)

    return out
