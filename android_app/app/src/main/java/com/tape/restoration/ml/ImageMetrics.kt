package com.tape.restoration.ml

import android.graphics.Bitmap
import kotlin.math.exp
import kotlin.math.log10

object ImageMetrics {

    fun psnr(a: Bitmap, b: Bitmap): Double {
        val pa = pixels(a)
        val pb = pixels(b)
        require(pa.size == pb.size) { "Ảnh so sánh phải cùng kích thước" }
        var sum = 0.0
        for (i in pa.indices) {
            for (shift in 0..16 step 8) {
                val d = ((pa[i] shr shift) and 0xFF) - ((pb[i] shr shift) and 0xFF)
                sum += d * d
            }
        }
        val mse = sum / (3.0 * pa.size)
        return if (mse == 0.0) 100.0 else 10 * log10(255.0 * 255.0 / mse)
    }

    /** Standard SSIM (Wang et al. 2004): luminance, 11x11 Gaussian window, sigma 1.5, valid area. */
    fun ssim(a: Bitmap, b: Bitmap): Double {
        val w = a.width
        val h = a.height
        require(w == b.width && h == b.height && w >= 11 && h >= 11) { "Ảnh so sánh phải cùng kích thước" }
        val x = luminance(a)
        val y = luminance(b)
        val n = x.size
        val muX = blur(x, w, h)
        val muY = blur(y, w, h)
        val xx = blur(FloatArray(n) { x[it] * x[it] }, w, h)
        val yy = blur(FloatArray(n) { y[it] * y[it] }, w, h)
        val xy = blur(FloatArray(n) { x[it] * y[it] }, w, h)
        val c1 = 0.01 * 0.01
        val c2 = 0.03 * 0.03
        var sum = 0.0
        for (i in muX.indices) {
            val mx = muX[i].toDouble()
            val my = muY[i].toDouble()
            val varX = xx[i] - mx * mx
            val varY = yy[i] - my * my
            val cov = xy[i] - mx * my
            sum += ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (varX + varY + c2))
        }
        return sum / muX.size
    }

    private val KERNEL = DoubleArray(11) { exp(-(it - 5.0) * (it - 5.0) / (2 * 1.5 * 1.5)) }
        .let { k -> FloatArray(11) { (k[it] / k.sum()).toFloat() } }

    private fun blur(src: FloatArray, w: Int, h: Int): FloatArray {
        val outW = w - 10
        val outH = h - 10
        val rows = FloatArray(outW * h)
        for (y in 0 until h) for (x in 0 until outW) {
            var s = 0f
            for (k in 0 until 11) s += KERNEL[k] * src[y * w + x + k]
            rows[y * outW + x] = s
        }
        val out = FloatArray(outW * outH)
        for (y in 0 until outH) for (x in 0 until outW) {
            var s = 0f
            for (k in 0 until 11) s += KERNEL[k] * rows[(y + k) * outW + x]
            out[y * outW + x] = s
        }
        return out
    }

    private fun luminance(b: Bitmap): FloatArray {
        val p = pixels(b)
        return FloatArray(p.size) {
            (0.299f * ((p[it] shr 16) and 0xFF) + 0.587f * ((p[it] shr 8) and 0xFF) + 0.114f * (p[it] and 0xFF)) / 255f
        }
    }

    private fun pixels(b: Bitmap) =
        IntArray(b.width * b.height).also { b.getPixels(it, 0, b.width, 0, 0, b.width, b.height) }
}
