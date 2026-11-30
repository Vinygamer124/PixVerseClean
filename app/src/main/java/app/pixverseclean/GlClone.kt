package app.pixverseclean

import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.opengl.GLES30
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.photo.Photo
import java.nio.Buffer
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Clone (exemplar-based) chạy trên GPU bằng OpenGL ES 3.0: PatchMatch + bỏ phiếu (kiểu Wexler/Barnes),
 * kim tự tháp 3 mức, khởi tạo mức thô bằng Telea. Thay cho bản CPU matchTemplate từng mảnh (vài phút/frame).
 * Phải tạo, dùng và close() trên CÙNG một thread (EGL context gắn với thread).
 */
class GlClone : AutoCloseable {

    @Volatile var broken = false

    private var dpy: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var ctx: EGLContext = EGL14.EGL_NO_CONTEXT
    private var surf: EGLSurface = EGL14.EGL_NO_SURFACE
    private var fbo = 0
    private var vao = 0
    private var progInit = 0
    private var progPm = 0
    private var progVote = 0
    private val live = HashSet<Int>()
    private val locs = HashMap<String, Int>()

    init {
        try {
            setupEgl()
            val ver = GLES20.glGetString(GLES20.GL_VERSION) ?: ""
            check(ver.startsWith("OpenGL ES 3")) { "Cần OpenGL ES 3.0 (máy báo: $ver)" }
            GLES20.glDisable(GLES20.GL_DITHER)
            GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)
            GLES20.glPixelStorei(GLES20.GL_PACK_ALIGNMENT, 1)
            progInit = link(COMMON + INIT_BODY)
            progPm = link(COMMON + PM_BODY)
            progVote = link(COMMON + VOTE_BODY)
            val a = IntArray(1)
            GLES20.glGenFramebuffers(1, a, 0); fbo = a[0]
            GLES30.glGenVertexArrays(1, a, 0); vao = a[0]
            GLES30.glBindVertexArray(vao)
        } catch (e: Throwable) {
            close()
            throw e
        }
    }

    // ------------------------------------------------------------------ EGL
    private fun setupEgl() {
        dpy = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        check(dpy != EGL14.EGL_NO_DISPLAY) { "EGL: không có display" }
        val v = IntArray(2)
        check(EGL14.eglInitialize(dpy, v, 0, v, 1)) { "EGL: initialize lỗi" }
        val attr = intArrayOf(
            EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR,
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_NONE
        )
        val cfgs = arrayOfNulls<EGLConfig>(1)
        val n = IntArray(1)
        check(EGL14.eglChooseConfig(dpy, attr, 0, cfgs, 0, 1, n, 0) && n[0] > 0) { "EGL: không có config ES3" }
        val cfg = cfgs[0]!!
        ctx = EGL14.eglCreateContext(
            dpy, cfg, EGL14.EGL_NO_CONTEXT,
            intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE), 0
        )
        check(ctx != EGL14.EGL_NO_CONTEXT) { "EGL: không tạo được context ES3" }
        surf = EGL14.eglCreatePbufferSurface(
            dpy, cfg, intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0
        )
        check(surf != EGL14.EGL_NO_SURFACE) { "EGL: không tạo được pbuffer" }
        check(EGL14.eglMakeCurrent(dpy, surf, surf, ctx)) { "EGL: makeCurrent lỗi" }
    }

    override fun close() {
        runCatching {
            if (dpy != EGL14.EGL_NO_DISPLAY && ctx != EGL14.EGL_NO_CONTEXT) {
                for (t in live) GLES20.glDeleteTextures(1, intArrayOf(t), 0)
                live.clear()
                for (p in intArrayOf(progInit, progPm, progVote)) if (p != 0) GLES20.glDeleteProgram(p)
                if (fbo != 0) GLES20.glDeleteFramebuffers(1, intArrayOf(fbo), 0)
                if (vao != 0) GLES30.glDeleteVertexArrays(1, intArrayOf(vao), 0)
            }
        }
        progInit = 0; progPm = 0; progVote = 0; fbo = 0; vao = 0
        runCatching {
            if (dpy != EGL14.EGL_NO_DISPLAY) {
                EGL14.eglMakeCurrent(dpy, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                if (surf != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(dpy, surf)
                if (ctx != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(dpy, ctx)
            }
            EGL14.eglReleaseThread()
        }
        surf = EGL14.EGL_NO_SURFACE
        ctx = EGL14.EGL_NO_CONTEXT
    }

    // ------------------------------------------------------------------ shader / program
    private fun compile(type: Int, src: String): Int {
        val s = GLES20.glCreateShader(type)
        GLES20.glShaderSource(s, src)
        GLES20.glCompileShader(s)
        val st = IntArray(1)
        GLES20.glGetShaderiv(s, GLES20.GL_COMPILE_STATUS, st, 0)
        if (st[0] == 0) {
            val log = GLES20.glGetShaderInfoLog(s)
            GLES20.glDeleteShader(s)
            throw RuntimeException("GLSL: $log")
        }
        return s
    }

    private fun link(fragSrc: String): Int {
        val vs = compile(GLES20.GL_VERTEX_SHADER, VERT)
        val fs = compile(GLES20.GL_FRAGMENT_SHADER, fragSrc)
        val p = GLES20.glCreateProgram()
        GLES20.glAttachShader(p, vs)
        GLES20.glAttachShader(p, fs)
        GLES20.glLinkProgram(p)
        GLES20.glDeleteShader(vs)
        GLES20.glDeleteShader(fs)
        val st = IntArray(1)
        GLES20.glGetProgramiv(p, GLES20.GL_LINK_STATUS, st, 0)
        if (st[0] == 0) {
            val log = GLES20.glGetProgramInfoLog(p)
            GLES20.glDeleteProgram(p)
            throw RuntimeException("GLSL link: $log")
        }
        return p
    }

    private fun u(p: Int, name: String): Int = locs.getOrPut("$p:$name") { GLES20.glGetUniformLocation(p, name) }

    // ------------------------------------------------------------------ texture / FBO
    private fun newTex(w: Int, h: Int, internal: Int, format: Int, type: Int, data: Buffer?): Int {
        val id = IntArray(1)
        GLES20.glGenTextures(1, id, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, id[0])
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, internal, w, h, 0, format, type, data)
        live.add(id[0])
        return id[0]
    }

    private fun rgbaTex(w: Int, h: Int, data: Buffer?): Int =
        newTex(w, h, GLES30.GL_RGBA8, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, data)

    private fun nnfTex(w: Int, h: Int): Int =
        newTex(w, h, GLES30.GL_RG16UI, GLES30.GL_RG_INTEGER, GLES20.GL_UNSIGNED_SHORT, null)

    private fun free(t: Int) {
        if (t != 0 && live.remove(t)) GLES20.glDeleteTextures(1, intArrayOf(t), 0)
    }

    private fun bind(unit: Int, tex: Int) {
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0 + unit)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex)
    }

    private fun target(tex: Int, w: Int, h: Int) {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fbo)
        GLES20.glFramebufferTexture2D(
            GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, tex, 0
        )
        val st = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER)
        check(st == GLES20.GL_FRAMEBUFFER_COMPLETE) { "FBO chưa hoàn chỉnh (0x${Integer.toHexString(st)})" }
        GLES20.glViewport(0, 0, w, h)
    }

    private fun draw() = GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, 3)

    private fun toBuf(m: Mat): ByteBuffer {
        val n = (m.total() * m.channels()).toInt()
        val arr = ByteArray(n)
        m.get(0, 0, arr)
        val bb = ByteBuffer.allocateDirect(n).order(ByteOrder.nativeOrder())
        bb.put(arr)
        bb.position(0)
        return bb
    }

    private fun readBgr(tex: Int, w: Int, h: Int): Mat {
        target(tex, w, h)
        val bb = ByteBuffer.allocateDirect(w * h * 4).order(ByteOrder.nativeOrder())
        GLES20.glReadPixels(0, 0, w, h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, bb)
        val arr = ByteArray(w * h * 4)
        bb.position(0)
        bb.get(arr)
        val rgba = Mat(h, w, CvType.CV_8UC4)
        rgba.put(0, 0, arr)
        val bgr = Mat()
        Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
        rgba.release()
        return bgr
    }

    // ------------------------------------------------------------------ các lượt GPU
    private fun passInit(dst: Int, w: Int, h: Int, info: Int, mode: Int, coarse: Int, cw: Int, ch: Int, dummy: Int) {
        GLES20.glUseProgram(progInit)
        target(dst, w, h)
        bind(0, info); bind(1, info); bind(3, if (mode == 1) coarse else dummy)
        GLES20.glUniform1i(u(progInit, "uImg"), 0)
        GLES20.glUniform1i(u(progInit, "uInfo"), 1)
        GLES20.glUniform1i(u(progInit, "uNnfC"), 3)
        GLES20.glUniform2i(u(progInit, "uSize"), w, h)
        GLES20.glUniform2i(u(progInit, "uSizeC"), cw, ch)
        GLES20.glUniform1i(u(progInit, "uMode"), mode)
        draw()
    }

    private fun passPm(dst: Int, w: Int, h: Int, img: Int, info: Int, nnf: Int, step: Int, seed: Int) {
        GLES20.glUseProgram(progPm)
        target(dst, w, h)
        bind(0, img); bind(1, info); bind(2, nnf)
        GLES20.glUniform1i(u(progPm, "uImg"), 0)
        GLES20.glUniform1i(u(progPm, "uInfo"), 1)
        GLES20.glUniform1i(u(progPm, "uNnf"), 2)
        GLES20.glUniform2i(u(progPm, "uSize"), w, h)
        GLES20.glUniform1i(u(progPm, "uStep"), step)
        GLES20.glUniform1i(u(progPm, "uSeed"), seed)
        draw()
    }

    private fun passVote(dst: Int, w: Int, h: Int, img: Int, info: Int, nnf: Int, centerOnly: Boolean) {
        GLES20.glUseProgram(progVote)
        target(dst, w, h)
        bind(0, img); bind(1, info); bind(2, nnf)
        GLES20.glUniform1i(u(progVote, "uImg"), 0)
        GLES20.glUniform1i(u(progVote, "uInfo"), 1)
        GLES20.glUniform1i(u(progVote, "uNnf"), 2)
        GLES20.glUniform2i(u(progVote, "uSize"), w, h)
        GLES20.glUniform1i(u(progVote, "uCenter"), if (centerOnly) 1 else 0)
        draw()
    }

    // ------------------------------------------------------------------ API
    /**
     * work: BGR (cửa sổ quanh watermark), unk: CV_8UC1 (255 = cần lấp). Trả về BGR cùng kích thước
     * (pixel đã biết giữ nguyên) hoặc null nếu cửa sổ quá nhỏ. Người gọi release() kết quả.
     */
    fun fill(work: Mat, unk: Mat, onStep: ((String) -> Unit)?): Mat? {
        val bigW = work.cols()
        val bigH = work.rows()
        if (bigW < 24 || bigH < 24) return null
        var levels = 3
        while (levels > 1 && (minOf(bigW, bigH) shr (levels - 1)) < 40) levels--
        val iters = intArrayOf(5, 6, 8)           // mức 0 (nét) .. mức 2 (thô)

        var prev: Mat? = null
        var prevNnf = 0
        var prevW = 0
        var prevH = 0
        try {
            for (k in levels - 1 downTo 0) {
                val w = maxOf(8, bigW shr k)
                val h = maxOf(8, bigH shr k)
                var finalNnf = 0
                var result: Mat? = null
                scoped {
                    val img = mat()
                    val m = mat()
                    if (k == 0) {
                        work.copyTo(img); unk.copyTo(m)
                    } else {
                        Imgproc.resize(work, img, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                        Imgproc.resize(unk, m, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                        Imgproc.threshold(m, m, 0.0, 255.0, Imgproc.THRESH_BINARY)
                    }

                    // giá trị khởi tạo cho vùng chưa biết
                    val start = mat()
                    val p0 = prev
                    if (p0 == null) {
                        Photo.inpaint(img, m, start, 3.0, Photo.INPAINT_TELEA)
                    } else {
                        val up = mat()
                        Imgproc.resize(p0, up, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
                        img.copyTo(start)
                        up.copyTo(start, m)
                    }

                    // info: R = chưa biết, G = cần NNF (mở rộng 3px), B = tâm mảnh nguồn hợp lệ, A = 255
                    val known = mat()
                    Core.compare(m, Scalar(0.0), known, Core.CMP_EQ)
                    val k7 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(7.0, 7.0)).keep()
                    val dil = mat()
                    Imgproc.dilate(m, dil, k7)
                    val valid = mat()
                    Imgproc.erode(known, valid, k7, Point(-1.0, -1.0), 1, Core.BORDER_CONSTANT, Scalar(0.0))
                    val a = Mat(h, w, CvType.CV_8UC1, Scalar(255.0)).keep()
                    val info = mat()
                    Core.merge(listOf(m, dil, valid, a), info)
                    val rgba = mat()
                    Imgproc.cvtColor(start, rgba, Imgproc.COLOR_BGR2RGBA)

                    var img0 = rgbaTex(w, h, toBuf(rgba))
                    var img1 = rgbaTex(w, h, toBuf(rgba))
                    val infoT = rgbaTex(w, h, toBuf(info))
                    var nnfA = nnfTex(w, h)
                    var nnfB = nnfTex(w, h)

                    if (prevNnf == 0) passInit(nnfA, w, h, infoT, 0, nnfB, 0, 0, nnfB)
                    else passInit(nnfA, w, h, infoT, 1, prevNnf, prevW, prevH, nnfB)
                    free(prevNnf); prevNnf = 0

                    val n = iters[k.coerceAtMost(2)]
                    val steps = intArrayOf(8, 4, 2, 1)
                    for (it in 0 until n) {
                        if (Jobs.cancel) throw CancelledException()
                        onStep?.invoke("OpenGL · mức ${levels - k}/$levels (${w}×${h}) · lần ${it + 1}/$n")
                        passPm(nnfB, w, h, img0, infoT, nnfA, steps[it % 4], it * 7 + k * 131 + 1)
                        val t = nnfA; nnfA = nnfB; nnfB = t
                        passVote(img1, w, h, img0, infoT, nnfA, k == 0 && it == n - 1)
                        val ti = img0; img0 = img1; img1 = ti
                        GLES20.glFinish()
                    }
                    result = readBgr(img0, w, h)
                    val err = GLES20.glGetError()
                    check(err == GLES20.GL_NO_ERROR) { "GL error 0x${Integer.toHexString(err)}" }

                    free(img0); free(img1); free(infoT); free(nnfB)
                    finalNnf = nnfA
                }
                prev?.release()
                prev = result
                prevNnf = finalNnf
                prevW = w
                prevH = h
            }
            val out = prev
            prev = null
            return out
        } finally {
            prev?.release()
            for (t in live.toList()) free(t)
        }
    }

    companion object {
        private const val VERT = """#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

        private const val COMMON = """#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;
uniform sampler2D uImg;
uniform sampler2D uInfo;
uniform ivec2 uSize;
const int R = 3;

uint pcg(uint v) {
  uint s = v * 747796405u + 2891336453u;
  uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
bool inb(ivec2 p) { return p.x >= 0 && p.y >= 0 && p.x < uSize.x && p.y < uSize.y; }
bool validSrc(ivec2 s) { return inb(s) && texelFetch(uInfo, s, 0).b > 0.5; }
"""

        private const val INIT_BODY = """
uniform usampler2D uNnfC;
uniform ivec2 uSizeC;
uniform int uMode;
out uvec4 oNnf;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  uvec2 res = uvec2(p);
  if (texelFetch(uInfo, p, 0).g > 0.5) {
    bool ok = false;
    if (uMode == 1) {
      ivec2 pc = min(p / 2, uSizeC - 1);
      ivec2 s = ivec2(texelFetch(uNnfC, pc, 0).xy) * 2 + (p - pc * 2);
      s = clamp(s, ivec2(0), uSize - 1);
      if (validSrc(s)) { res = uvec2(s); ok = true; }
    }
    if (!ok) {
      uint h = pcg(uint(p.x) * 1973u + uint(p.y) * 9277u + 7u);
      for (int i = 0; i < 48; i++) {
        h = pcg(h); int x = int(h % uint(uSize.x));
        h = pcg(h); int y = int(h % uint(uSize.y));
        if (validSrc(ivec2(x, y))) { res = uvec2(uint(x), uint(y)); break; }
      }
    }
  }
  oNnf = uvec4(res, 0u, 0u);
}
"""

        private const val PM_BODY = """
uniform usampler2D uNnf;
uniform int uStep;
uniform int uSeed;
out uvec4 oNnf;

float dist(ivec2 p, ivec2 s, float cut) {
  float acc = 0.0;
  for (int dy = -R; dy <= R; dy++) {
    for (int dx = -R; dx <= R; dx++) {
      ivec2 q = p + ivec2(dx, dy);
      if (!inb(q)) continue;
      vec3 d = texelFetch(uImg, q, 0).rgb - texelFetch(uImg, s + ivec2(dx, dy), 0).rgb;
      acc += dot(d, d);
    }
    if (acc > cut) return acc;
  }
  return acc;
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  uvec2 cur = texelFetch(uNnf, p, 0).xy;
  if (texelFetch(uInfo, p, 0).g < 0.5) { oNnf = uvec4(cur, 0u, 0u); return; }
  ivec2 best = ivec2(cur);
  float bd = validSrc(best) ? dist(p, best, 1e30) : 1e30;

  ivec2 dirs[4] = ivec2[4](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
  for (int k = 0; k < 4; k++) {
    ivec2 o = dirs[k] * uStep;
    ivec2 n = p + o;
    if (!inb(n)) continue;
    ivec2 c = ivec2(texelFetch(uNnf, n, 0).xy) - o;
    if (!validSrc(c)) continue;
    float d = dist(p, c, bd);
    if (d < bd) { bd = d; best = c; }
  }

  uint h = pcg(uint(p.x) * 1973u + uint(p.y) * 9277u + uint(uSeed) * 26699u + 1u);
  float rad = float(max(uSize.x, uSize.y)) * 0.5;
  for (int i = 0; i < 10; i++) {
    h = pcg(h); float rx = float(h & 0xFFFFu) / 65535.0 * 2.0 - 1.0;
    h = pcg(h); float ry = float(h & 0xFFFFu) / 65535.0 * 2.0 - 1.0;
    ivec2 c = best + ivec2(int(rx * rad), int(ry * rad));
    if (validSrc(c)) {
      float d = dist(p, c, bd);
      if (d < bd) { bd = d; best = c; }
    }
    rad *= 0.5;
    if (rad < 1.0) break;
  }
  for (int j = 0; j < 2; j++) {
    h = pcg(h); float rx = float(h & 0xFFFFu) / 65535.0;
    h = pcg(h); float ry = float(h & 0xFFFFu) / 65535.0;
    ivec2 c = ivec2(int(rx * float(uSize.x)), int(ry * float(uSize.y)));
    if (validSrc(c)) {
      float d = dist(p, c, bd);
      if (d < bd) { bd = d; best = c; }
    }
  }
  oNnf = uvec4(uvec2(best), 0u, 0u);
}
"""

        private const val VOTE_BODY = """
uniform usampler2D uNnf;
uniform int uCenter;
out vec4 oColor;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 c = texelFetch(uImg, p, 0);
  vec4 info = texelFetch(uInfo, p, 0);
  if (info.r < 0.5) { oColor = c; return; }
  if (uCenter == 1) {
    ivec2 s = ivec2(texelFetch(uNnf, p, 0).xy);
    oColor = validSrc(s) ? vec4(texelFetch(uImg, s, 0).rgb, 1.0) : c;
    return;
  }
  vec3 acc = vec3(0.0);
  float w = 0.0;
  for (int dy = -R; dy <= R; dy++) {
    for (int dx = -R; dx <= R; dx++) {
      ivec2 q = p + ivec2(dx, dy);
      if (!inb(q)) continue;
      if (texelFetch(uInfo, q, 0).g < 0.5) continue;
      ivec2 sq = ivec2(texelFetch(uNnf, q, 0).xy);
      if (!validSrc(sq)) continue;
      acc += texelFetch(uImg, sq - ivec2(dx, dy), 0).rgb;
      w += 1.0;
    }
  }
  oColor = (w > 0.5) ? vec4(acc / w, 1.0) : c;
}
"""
    }
}
