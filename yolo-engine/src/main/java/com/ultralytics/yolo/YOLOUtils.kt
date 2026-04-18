package com.ultralytics.yolo

import android.content.Context
import android.graphics.Color
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

object YOLOUtils {
    fun loadModelFile(context: Context, modelPath: String): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(modelPath)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    fun ensureTFLiteExtension(path: String): String {
        return if (path.endsWith(".tflite")) path else "$path.tflite"
    }
}

val ultralyticsColors = listOf(
    Color.parseColor("#FF3838"),
    Color.parseColor("#FF9D1E"),
    Color.parseColor("#FBFF1E"),
    Color.parseColor("#1EFF1E"),
    Color.parseColor("#1EE3FF"),
    Color.parseColor("#1E1EFF"),
    Color.parseColor("#8E1EFF"),
    Color.parseColor("#FF1EE3"),
    Color.parseColor("#FF1E1E")
)
