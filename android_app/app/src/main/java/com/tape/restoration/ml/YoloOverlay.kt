package com.tape.restoration.ml

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** Draws boxes, labels and (for segmentation) translucent masks on a screen-sized copy of the image. */
object YoloOverlay {

    private const val MAX_SIDE = 1280f
    private val PALETTE = intArrayOf(
        0xFFD32F2F.toInt(), 0xFF1565C0.toInt(), 0xFF2E7D32.toInt(), 0xFFBF360C.toInt(), 0xFF7B1FA2.toInt(),
        0xFF00695C.toInt(), 0xFF5D4037.toInt(), 0xFFC2185B.toInt(), 0xFF283593.toInt(), 0xFF455A64.toInt()
    )

    fun draw(src: Bitmap, predictions: List<YoloPrediction>, classNames: List<String>): Bitmap {
        val scale = min(1f, MAX_SIDE / max(src.width, src.height))
        val w = max(1, (src.width * scale).roundToInt())
        val h = max(1, (src.height * scale).roundToInt())
        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawBitmap(src, null, RectF(0f, 0f, w.toFloat(), h.toFloat()), Paint(Paint.FILTER_BITMAP_FLAG))

        for (p in predictions) {
            val mask = p.mask(w, h) ?: continue
            val tint = PALETTE[p.classId % PALETTE.size] and 0x00FFFFFF or (0x80 shl 24)
            val pixels = IntArray(mask.bits.size) { if (mask.bits[it]) tint else Color.TRANSPARENT }
            val layer = Bitmap.createBitmap(pixels, mask.width, mask.height, Bitmap.Config.ARGB_8888)
            canvas.drawBitmap(layer, mask.left.toFloat(), mask.top.toFloat(), null)
            layer.recycle()
        }

        val unit = max(w, h) / 640f
        val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 3f * unit }
        val fill = Paint()
        val text = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; textSize = 18f * unit; isFakeBoldText = true }
        for (p in predictions.asReversed()) { // best score drawn last, on top
            val color = PALETTE[p.classId % PALETTE.size]
            stroke.color = color
            fill.color = color
            val box = RectF(p.box.left * scale, p.box.top * scale, p.box.right * scale, p.box.bottom * scale)
            canvas.drawRect(box, stroke)

            val label = "${classNames[p.classId]} ${(p.score * 100).roundToInt()}%"
            val labelW = text.measureText(label) + 8f * unit
            val labelH = 24f * unit
            val left = box.left.coerceIn(0f, max(0f, w - labelW))
            val top = max(0f, box.top - labelH)
            canvas.drawRect(left, top, left + labelW, top + labelH, fill)
            canvas.drawText(label, left + 4f * unit, top + 18f * unit, text)
        }
        return out
    }
}
