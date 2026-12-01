package app.pixverseclean

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.photo.Photo

/** Xoá vùng mặt nạ bằng inpainting cổ điển (không AI). Sửa trực tiếp trên `frame`. */
object Inpainter {

    fun clean(
        frame: Mat, mask: Mat, mode: Mode, gl: GlClone? = null, ai: AiModel? = null,
        onStep: ((String) -> Unit)? = null
    ) {
        val bb = Imgproc.boundingRect(mask)
        if (bb.width <= 0 || bb.height <= 0) return
        val s = maxOf(1.0, frame.cols() / 768.0)
        val pad = (24 * s).toInt()
        val x0 = maxOf(0, bb.x - pad)
        val y0 = maxOf(0, bb.y - pad)
        val x1 = minOf(frame.cols(), bb.x + bb.width + pad)
        val y1 = minOf(frame.rows(), bb.y + bb.height + pad)
        val r = Rect(x0, y0, x1 - x0, y1 - y0)
        if (mode.model != null && ai != null && !ai.broken) {
            val ok = try {
                migan(frame, mask, bb, s, ai)
            } catch (e: CancelledException) {
                throw e
            } catch (e: Throwable) {
                ai.broken = true            // lỗi model -> các frame sau dùng Telea
                onStep?.invoke("${mode.model?.title} lỗi: ${e.message?.take(80)} → dùng Telea")
                false
            }
            if (ok) return
        }
        if (mode == Mode.CLONE && gl != null && !gl.broken) {
            val ok = try {
                cloneGl(frame, mask, r, s, gl, onStep)
            } catch (e: CancelledException) {
                throw e
            } catch (e: Throwable) {
                gl.broken = true            // lỗi GPU -> các frame sau dùng Telea
                onStep?.invoke("OpenGL lỗi: ${e.message?.take(80)} → dùng Telea")
                false
            }
            if (ok) return
        }
        telea(frame, mask, r, s)
    }

    // ---------- Nhanh: Telea + khôi phục grain ----------
    private fun telea(frame: Mat, mask: Mat, r: Rect, s: Double) = scoped {
        val crop = Mat(frame, r)
        val mc = Mat(mask, r)
        val inp = mat()
        Photo.inpaint(crop, mc, inp, 6.0 * s, Photo.INPAINT_TELEA)
        blendBack(crop, inp, mc, s, grain = true)
    }

    // ---------- MI-GAN: AI inpainting (ONNX Runtime, NNAPI GPU/NPU hoặc CPU), xem AiModel.kt ----------
    private fun migan(frame: Mat, mask: Mat, bb: Rect, s: Double, ai: AiModel): Boolean = scoped {
        // Cửa sổ ngữ cảnh quanh mặt nạ: ~1.6x cạnh dài của bbox, ép về 512x512 trong AiModel.
        val minPad = (24 * s).toInt()
        val want = (maxOf(bb.width, bb.height) * 1.6).toInt()
        val cw = minOf(frame.cols(), maxOf(want, bb.width + 2 * minPad))
        val ch = minOf(frame.rows(), maxOf(want, bb.height + 2 * minPad))
        val cx = (bb.x + bb.width / 2 - cw / 2).coerceIn(0, frame.cols() - cw)
        val cy = (bb.y + bb.height / 2 - ch / 2).coerceIn(0, frame.rows() - ch)
        val wr = Rect(cx, cy, cw, ch)

        val crop = Mat(frame, wr)
        val hole = Mat(mask, wr).clone().keep()
        val res = ai.fill(crop, hole).keep()
        blendBack(crop, res, hole, s, grain = true)
        true
    }

    // ---------- Clone: PatchMatch trên GPU (OpenGL ES 3.0), xem GlClone.kt ----------
    private fun cloneGl(
        frame: Mat, mask: Mat, r: Rect, s: Double, gl: GlClone, onStep: ((String) -> Unit)?
    ): Boolean = scoped {
        val sp = (90 * s).toInt()
        val wx0 = maxOf(0, r.x - sp)
        val wy0 = maxOf(0, r.y - sp)
        val wx1 = minOf(frame.cols(), r.x + r.width + sp)
        val wy1 = minOf(frame.rows(), r.y + r.height + sp)
        val wr = Rect(wx0, wy0, wx1 - wx0, wy1 - wy0)

        val crop = Mat(frame, wr)
        val work = crop.clone().keep()
        val unk0 = Mat(mask, wr).clone().keep()

        val res = gl.fill(work, unk0, onStep) ?: return@scoped false
        res.keep()
        blendBack(crop, res, unk0, s, grain = false)
        true
    }

    // ---------- trộn kết quả vào khung, mép mềm, tuỳ chọn thêm grain ----------
    private fun blendBack(crop: Mat, filled: Mat, mc: Mat, s: Double, grain: Boolean) = scoped {
        val soft = mat()
        mc.convertTo(soft, CvType.CV_32F, 1.0 / 255.0)
        Imgproc.GaussianBlur(soft, soft, Size(0.0, 0.0), 1.5 * s)
        val soft3 = mat(); Core.merge(listOf(soft, soft, soft), soft3)
        val om = mat()
        Core.multiply(soft, Scalar(-1.0), om)
        Core.add(om, Scalar(1.0), om)
        val om3 = mat(); Core.merge(listOf(om, om, om), om3)

        val f32 = mat(); filled.convertTo(f32, CvType.CV_32FC3)
        if (grain) {
            val gray = mat(); Imgproc.cvtColor(crop, gray, Imgproc.COLOR_BGR2GRAY)
            val gf = mat(); gray.convertTo(gf, CvType.CV_32F)
            val low = mat(); Imgproc.GaussianBlur(gf, low, Size(0.0, 0.0), 2.0)
            val hp = mat(); Core.subtract(gf, low, hp)
            val ke = Imgproc.getStructuringElement(
                Imgproc.MORPH_RECT, Size(oddSize(21 * s), oddSize(21 * s))
            ).keep()
            val dil = mat(); Imgproc.dilate(mc, dil, ke)
            val ring = mat(); Core.subtract(dil, mc, ring)
            var sigma = 0.0
            if (Core.countNonZero(ring) > 50) {
                val mu = MatOfDouble(); val sd = MatOfDouble()
                Core.meanStdDev(hp, mu, sd, ring)
                sigma = sd.get(0, 0)[0]
            }
            // grain chỉ theo độ sáng (3 kênh cùng giá trị) -> không sinh nhiễu màu; sigma bị chặn
            val sg = if (sigma.isNaN()) 0.0 else minOf(sigma, 3.0)
            val n1 = mat()
            n1.create(crop.size(), CvType.CV_32FC1)
            Core.randn(n1, 0.0, sg)
            val noise = mat(); Core.merge(listOf(n1, n1, n1), noise)
            Core.multiply(noise, soft3, noise)
            Core.multiply(noise, Scalar(0.8, 0.8, 0.8), noise)
            Core.add(f32, noise, f32)
        }
        val c32 = mat(); crop.convertTo(c32, CvType.CV_32FC3)
        Core.multiply(f32, soft3, f32)
        Core.multiply(c32, om3, c32)
        Core.add(f32, c32, f32)
        f32.convertTo(crop, CvType.CV_8UC3)           // ghi thẳng vào khung gốc (crop là view)
    }
}
