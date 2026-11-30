package app.pixverseclean

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.photo.Photo

/** Xoá vùng mặt nạ bằng inpainting cổ điển (không AI). Sửa trực tiếp trên `frame`. */
object Inpainter {

    fun clean(frame: Mat, mask: Mat, mode: Mode) {
        val bb = Imgproc.boundingRect(mask)
        if (bb.width <= 0 || bb.height <= 0) return
        val s = maxOf(1.0, frame.cols() / 768.0)
        val pad = (24 * s).toInt()
        val x0 = maxOf(0, bb.x - pad)
        val y0 = maxOf(0, bb.y - pad)
        val x1 = minOf(frame.cols(), bb.x + bb.width + pad)
        val y1 = minOf(frame.rows(), bb.y + bb.height + pad)
        val r = Rect(x0, y0, x1 - x0, y1 - y0)
        if (mode == Mode.CLONE) cloneFill(frame, mask, r, s) else telea(frame, mask, r, s)
    }

    // ---------- Nhanh: Telea + khôi phục grain ----------
    private fun telea(frame: Mat, mask: Mat, r: Rect, s: Double) = scoped {
        val crop = Mat(frame, r)
        val mc = Mat(mask, r)
        val inp = mat()
        Photo.inpaint(crop, mc, inp, 6.0 * s, Photo.INPAINT_TELEA)
        blendBack(crop, inp, mc, s, grain = true)
    }

    // ---------- Clone: lấp từng mảnh bằng mảnh nền thật giống nhất ----------
    private fun cloneFill(frame: Mat, mask: Mat, r: Rect, s: Double) = scoped {
        val sp = (90 * s).toInt()
        val wx0 = maxOf(0, r.x - sp)
        val wy0 = maxOf(0, r.y - sp)
        val wx1 = minOf(frame.cols(), r.x + r.width + sp)
        val wy1 = minOf(frame.rows(), r.y + r.height + sp)
        val wr = Rect(wx0, wy0, wx1 - wx0, wy1 - wy0)

        val crop = Mat(frame, wr)
        val work = crop.clone().keep()
        val unk0 = Mat(mask, wr).clone().keep()
        val unk = unk0.clone().keep()

        exemplar(work, unk, 4)

        if (Core.countNonZero(unk) > 0) {            // phần không tìm được mảnh nguồn -> Telea
            val fb = mat()
            Photo.inpaint(work, unk, fb, 6.0 * s, Photo.INPAINT_TELEA)
            fb.copyTo(work, unk)
        }
        blendBack(crop, work, unk0, s, grain = false)
    }

    private fun exemplar(work: Mat, unk: Mat, h: Int) = scoped {
        val p = 2 * h + 1
        val lab8 = mat()
        Imgproc.cvtColor(work, lab8, Imgproc.COLOR_BGR2Lab)
        val lab = mat()
        lab8.convertTo(lab, CvType.CV_32FC3)
        val k3 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0)).keep()

        val known = mat(); val known32 = mat(); val kc = mat(); val bd = mat(); val dk = mat()
        var iter = 0
        while (Core.countNonZero(unk) > 0 && iter++ < 6000) {
            Core.compare(unk, Scalar(0.0), known, Core.CMP_EQ)            // 255 = đã biết
            known.convertTo(known32, CvType.CV_32F, 1.0 / 255.0)
            Imgproc.dilate(known, dk, k3)
            Core.bitwise_and(unk, dk, bd)                                  // biên vùng chưa biết
            if (Core.countNonZero(bd) == 0) break

            Imgproc.boxFilter(known32, kc, -1, Size(p.toDouble(), p.toDouble()),
                Point(-1.0, -1.0), true, Core.BORDER_CONSTANT)
            val mm = Core.minMaxLoc(kc, bd)                                // điểm biên có nhiều lân cận đã biết nhất
            val x = mm.maxLoc.x.toInt()
            val y = mm.maxLoc.y.toInt()
            val xa = maxOf(0, x - h); val ya = maxOf(0, y - h)
            val xb = minOf(work.cols(), x + h + 1); val yb = minOf(work.rows(), y + h + 1)
            val pr = Rect(xa, ya, xb - xa, yb - ya)

            val tpl = Mat(lab, pr)
            val tm = Mat(known32, pr)
            val res = Mat()
            Imgproc.matchTemplate(lab, tpl, res, Imgproc.TM_SQDIFF, tm)

            // chỉ nhận mảnh nguồn nằm hoàn toàn trong vùng đã biết
            val valid = Mat()
            Imgproc.erode(known, valid, Mat.ones(pr.height, pr.width, CvType.CV_8U),
                Point(0.0, 0.0), 1, Core.BORDER_CONSTANT, Scalar(0.0))
            val vsub = Mat(valid, Rect(0, 0, res.cols(), res.rows()))
            val inv = Mat()
            Core.bitwise_not(vsub, inv)
            res.setTo(Scalar(1e30), inv)
            val best = Core.minMaxLoc(res)
            res.release(); valid.release(); inv.release()
            if (best.minVal >= 1e29) break

            val sx = best.minLoc.x.toInt()
            val sy = best.minLoc.y.toInt()
            val srcRect = Rect(sx, sy, pr.width, pr.height)
            val um = Mat(unk, pr)
            Mat(work, srcRect).copyTo(Mat(work, pr), um)
            Mat(lab, srcRect).copyTo(Mat(lab, pr), um)
            um.setTo(Scalar(0.0))
        }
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
            val noise = mat()
            noise.create(crop.size(), CvType.CV_32FC3)
            Core.randn(noise, 0.0, sigma)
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
