package com.tape.restoration.ui

import android.graphics.Typeface
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import android.widget.TableLayout
import android.widget.TableRow
import android.widget.TextView
import com.tape.restoration.R
import java.util.Locale

fun Int.dp(view: View) = (this * view.resources.displayMetrics.density).toInt()

/** Decimal comma, as written in Vietnamese. */
fun format(pattern: String, vararg args: Any?): String = String.format(Locale("vi", "VN"), pattern, *args)

/** Milliseconds below 10 s, seconds above. */
fun duration(ms: Double) = if (ms < 10_000) format("%.0f ms", ms) else format("%.1f giây", ms / 1000)

class Cell(val text: String, val color: Int = R.color.text_primary, val bold: Boolean = false)

fun LinearLayout.addText(text: String, style: Int, color: Int? = null, bold: Boolean = false, topMargin: Int = 0): TextView {
    val view = TextView(context)
    view.setTextAppearance(style)
    view.text = text
    color?.let { view.setTextColor(context.getColor(it)) }
    if (bold) view.setTypeface(view.typeface, Typeface.BOLD)
    addView(view, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
        .apply { this.topMargin = topMargin.dp(this@addText) })
    return view
}

/** Label on the left, value on the right; long values wrap. */
fun TableLayout.addDetail(label: String, value: String) {
    val row = TableRow(context)
    for ((i, text) in listOf(label, value).withIndex()) {
        val view = TextView(context)
        view.setTextAppearance(if (i == 0) R.style.Text_Note else R.style.Text_Body)
        view.text = text
        view.gravity = if (i == 0) Gravity.START else Gravity.END
        view.setPadding(if (i == 0) 0 else 12.dp(this), 4.dp(this), 0, 4.dp(this))
        row.addView(view)
    }
    addView(row)
}

/** First row is the header; first column is left-aligned, the others right-aligned. */
fun LinearLayout.addTable(rows: List<List<Cell>>, topMargin: Int = 8) {
    val table = TableLayout(context)
    table.isStretchAllColumns = true
    table.setColumnShrinkable(0, true)
    for ((r, cells) in rows.withIndex()) {
        val row = TableRow(context)
        for ((c, cell) in cells.withIndex()) {
            val view = TextView(context)
            view.setTextAppearance(if (r == 0) R.style.Text_Note else R.style.Text_Body)
            view.textSize = 13f
            view.text = cell.text
            view.gravity = if (c == 0) Gravity.START else Gravity.END
            if (r > 0) view.setTextColor(context.getColor(cell.color))
            if (cell.bold) view.setTypeface(view.typeface, Typeface.BOLD)
            view.setPadding(if (c == 0) 0 else 8.dp(this), 6.dp(this), 0, 6.dp(this))
            row.addView(view)
        }
        table.addView(row)
        if (r < rows.lastIndex) {
            val line = View(context)
            line.setBackgroundColor(context.getColor(R.color.outline))
            table.addView(line, TableLayout.LayoutParams(TableLayout.LayoutParams.MATCH_PARENT, 1))
        }
    }
    addView(table, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
        .apply { this.topMargin = topMargin.dp(this@addTable) })
}
