package com.tape.restoration.ui

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.Bundle
import android.util.AttributeSet
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.accessibility.AccessibilityNodeInfo
import android.widget.SeekBar
import com.tape.restoration.R
import kotlin.math.abs
import kotlin.math.min

/**
 * Shows one image, or two images of the same size with a movable divider: [before] on the left,
 * [after] on the right. Drag or tap to move it; arrow keys and accessibility scroll work too.
 */
class CompareView @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {

    private var before: Bitmap? = null
    private var after: Bitmap? = null
    private var fraction = 0.5f

    private val density = resources.displayMetrics.density
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop
    private val target = RectF()
    private val imagePaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        strokeWidth = 3 * density
        setShadowLayer(3 * density, 0f, 0f, 0x80000000.toInt())
    }
    private val arrowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = context.getColor(R.color.primary)
        style = Paint.Style.STROKE
        strokeWidth = 2 * density
        strokeCap = Paint.Cap.ROUND
    }
    private val pillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xB3000000.toInt() }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 13 * resources.displayMetrics.scaledDensity
    }
    private var downX = 0f
    private var downY = 0f
    private var dragging = false

    fun setImages(before: Bitmap?, after: Bitmap?) {
        if (this.before === before && this.after === after) return
        if (this.after == null && after != null) fraction = 0.5f
        this.before = before
        this.after = after
        invalidate()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val width = MeasureSpec.getSize(widthMeasureSpec)
        // Fixed 4:3 frame: the page does not jump when another image is selected.
        setMeasuredDimension(width, min(width * 3 / 4, (420 * density).toInt()))
    }

    override fun onDraw(canvas: Canvas) {
        canvas.drawColor(context.getColor(R.color.image_backdrop))
        val first = before ?: return
        val scale = min(width.toFloat() / first.width, height.toFloat() / first.height)
        val w = first.width * scale
        val h = first.height * scale
        target.set((width - w) / 2, (height - h) / 2, (width + w) / 2, (height + h) / 2)
        canvas.drawBitmap(first, null, target, imagePaint)

        val second = after ?: return
        val x = target.left + w * fraction
        canvas.save()
        canvas.clipRect(x, target.top, target.right, target.bottom)
        canvas.drawBitmap(second, null, target, imagePaint)
        canvas.restore()

        val cy = target.centerY()
        val radius = 16 * density
        canvas.drawLine(x, target.top, x, target.bottom, linePaint)
        canvas.drawCircle(x, cy, radius, linePaint)
        val a = 4 * density
        for (side in intArrayOf(-1, 1)) {
            canvas.drawLine(x + side * 1.2f * a, cy - a, x + side * 2.2f * a, cy, arrowPaint)
            canvas.drawLine(x + side * 1.2f * a, cy + a, x + side * 2.2f * a, cy, arrowPaint)
        }
        val left = "Trước"
        val right = "Sau"
        val leftW = textPaint.measureText(left) + 16 * density
        val rightW = textPaint.measureText(right) + 16 * density
        val margin = 8 * density
        if (x > target.left + leftW + margin) pill(canvas, left, target.left + margin, leftW)
        if (x < target.right - rightW - margin) pill(canvas, right, target.right - margin - rightW, rightW)
    }

    private fun pill(canvas: Canvas, text: String, x: Float, w: Float) {
        val h = textPaint.textSize + 10 * density
        val y = target.top + 8 * density
        canvas.drawRoundRect(x, y, x + w, y + h, h / 2, h / 2, pillPaint)
        canvas.drawText(text, x + 8 * density, y + h / 2 - (textPaint.ascent() + textPaint.descent()) / 2, textPaint)
    }

    private fun moveTo(value: Float) {
        fraction = value.coerceIn(0f, 1f)
        invalidate()
    }

    @SuppressLint("ClickableViewAccessibility") // taps position the divider, handled right here
    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (after == null) return false
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                downY = event.y
                dragging = false
            }
            MotionEvent.ACTION_MOVE -> {
                val dx = abs(event.x - downX)
                // Vertical moves are left to the scrolling page.
                if (!dragging && dx > touchSlop && dx > abs(event.y - downY)) {
                    dragging = true
                    parent.requestDisallowInterceptTouchEvent(true)
                }
                if (dragging) moveTo((event.x - target.left) / target.width())
            }
            MotionEvent.ACTION_UP -> if (!dragging) moveTo((event.x - target.left) / target.width())
        }
        return true
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent): Boolean {
        val step = when (keyCode) {
            KeyEvent.KEYCODE_DPAD_LEFT -> -0.1f
            KeyEvent.KEYCODE_DPAD_RIGHT -> 0.1f
            else -> 0f
        }
        if (after == null || step == 0f) return super.onKeyDown(keyCode, event)
        moveTo(fraction + step)
        return true
    }

    override fun getAccessibilityClassName(): CharSequence =
        if (after == null) super.getAccessibilityClassName() else SeekBar::class.java.name

    override fun onInitializeAccessibilityNodeInfo(info: AccessibilityNodeInfo) {
        super.onInitializeAccessibilityNodeInfo(info)
        if (after == null) return
        info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_FORWARD)
        info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_BACKWARD)
    }

    override fun performAccessibilityAction(action: Int, arguments: Bundle?): Boolean {
        val step = when (action) {
            AccessibilityNodeInfo.ACTION_SCROLL_FORWARD -> 0.1f
            AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD -> -0.1f
            else -> return super.performAccessibilityAction(action, arguments)
        }
        if (after == null) return false
        moveTo(fraction + step)
        return true
    }
}
