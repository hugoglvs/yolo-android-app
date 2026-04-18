package com.example.yolo.ui.screen

import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Paint
import android.util.Log
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.ultralytics.yolo.Detection
import com.ultralytics.yolo.YOLOUtils
import com.ultralytics.yolo.toAABB
import com.example.yolo.manager.ModelManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ResultScreen(
    imagePath: String,
    onBack: () -> Unit
) {
    val context = LocalContext.current
    val selectedModel by ModelManager.selectedModel.collectAsStateWithLifecycle()
    val confidenceThreshold by ModelManager.confidenceThreshold.collectAsStateWithLifecycle()
    val iouThreshold by ModelManager.iouThreshold.collectAsStateWithLifecycle()
    
    var showLabel by remember { mutableStateOf(true) }
    var showConfidence by remember { mutableStateOf(true) }

    var detections by remember { mutableStateOf<List<Detection>>(emptyList()) }
    var resultBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var maskBitmap by remember { mutableStateOf<Bitmap?>(null) }
    
    val predictor = remember(selectedModel) { ModelManager.getPredictor(context) }

    LaunchedEffect(imagePath, predictor, confidenceThreshold, iouThreshold) {
        withContext(Dispatchers.Default) {
            try {
                Log.d("ResultScreen", "Loading image: $imagePath")
                
                // Subsample large images to avoid OOM
                val options = BitmapFactory.Options().apply {
                    inJustDecodeBounds = true
                }
                BitmapFactory.decodeFile(imagePath, options)
                
                // Target a max dimension (e.g., 1920) for the UI and inference
                val maxDim = 1920
                var sampleSize = 1
                if (options.outHeight > maxDim || options.outWidth > maxDim) {
                    val halfHeight = options.outHeight / 2
                    val halfWidth = options.outWidth / 2
                    while (halfHeight / sampleSize >= maxDim && halfWidth / sampleSize >= maxDim) {
                        sampleSize *= 2
                    }
                }
                
                val finalOptions = BitmapFactory.Options().apply {
                    inSampleSize = sampleSize
                }
                val bitmap = BitmapFactory.decodeFile(imagePath, finalOptions)

                if (bitmap != null) {
                    Log.d("ResultScreen", "Running inference on static image (${bitmap.width}x${bitmap.height})...")
                    val result = predictor?.predict(bitmap, bitmap.width, bitmap.height)
                    withContext(Dispatchers.Main) {
                        resultBitmap = bitmap
                        result?.let {
                            detections = it.toDetections()
                            maskBitmap = it.masks?.combinedMask
                            Log.d("ResultScreen", "Found ${detections.size} detections")
                        }
                    }
                } else {
                    Log.e("ResultScreen", "Failed to decode image file")
                }
            } catch (e: Exception) {
                Log.e("ResultScreen", "Error during static inference", e)
            }
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Result") },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back")
                    }
                }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
        ) {
            // Container for Image + Canvas
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f),
                contentAlignment = Alignment.Center
            ) {
                resultBitmap?.let { bmp ->
                    // Wrap both in a Box that strictly follows image aspect ratio
                    Box(
                        modifier = Modifier
                            .fillMaxHeight()
                            .aspectRatio(bmp.width.toFloat() / bmp.height.toFloat())
                    ) {
                        Image(
                            bitmap = bmp.asImageBitmap(),
                            contentDescription = "Result Image",
                            modifier = Modifier.fillMaxSize(),
                            contentScale = ContentScale.FillBounds
                        )

                        maskBitmap?.let { mask ->
                            Image(
                                bitmap = mask.asImageBitmap(),
                                contentDescription = null,
                                modifier = Modifier.fillMaxSize(),
                                alpha = 0.5f,
                                contentScale = ContentScale.FillBounds
                            )
                        }

                        Canvas(modifier = Modifier.fillMaxSize()) {
                            detections.forEach { detection ->
                                var topY = 0f
                                var leftX = 0f

                                val obb = detection.obb
                                if (obb != null) {
                                    val poly = obb.toPolygon()
                                    topY = poly.minOf { it.y } * size.height
                                    leftX = poly.minOf { it.x } * size.width

                                    val path = Path().apply {
                                        val p0 = poly[0]
                                        moveTo(p0.x * size.width, p0.y * size.height)
                                        for (i in 1 until poly.size) {
                                            lineTo(poly[i].x * size.width, poly[i].y * size.height)
                                        }
                                        close()
                                    }
                                    drawPath(path = path, color = Color.Red, style = Stroke(width = 2.dp.toPx()))
                                } 
                                // 2. Draw standard Box
                                else if (detection.probs == null) {
                                    val rect = detection.boundingBox
                                    topY = rect.top * size.height
                                    leftX = rect.left * size.width

                                    drawRect(
                                        color = Color.Red,
                                        topLeft = Offset(rect.left * size.width, rect.top * size.height),
                                        size = Size((rect.right - rect.left) * size.width, (rect.bottom - rect.top) * size.height),
                                        style = Stroke(width = 2.dp.toPx())
                                    )
                                } else {
                                    // Classification
                                    topY = 20.dp.toPx()
                                    leftX = 20.dp.toPx()
                                }

                                // 3. Draw Labels next to box
                                if (showLabel || showConfidence) {
                                    drawContext.canvas.nativeCanvas.apply {
                                        val textParts = mutableListOf<String>()
                                        if (showLabel) textParts.add(detection.label)
                                        if (showConfidence) textParts.add("${(detection.confidence * 100).toInt()}%")
                                        
                                        val text = textParts.joinToString(" ")
                                        val paint = Paint().apply {
                                            color = Color.Red.toArgb()
                                            textSize = 14.sp.toPx()
                                            isFakeBoldText = true
                                        }
                                        drawText(text, leftX, topY - 5.dp.toPx(), paint)
                                    }
                                }

                                // 4. Draw Keypoints
                                detection.keypoints?.let { kp ->
                                    kp.xyn.forEachIndexed { i, point ->
                                        if (kp.conf[i] > 0.5f) {
                                            drawCircle(
                                                color = Color.Green,
                                                radius = 3.dp.toPx(),
                                                center = Offset(point.first * size.width, point.second * size.height)
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Controls
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 8.dp)
            ) {
                // Visibility Toggles
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceEvenly,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("Label", style = MaterialTheme.typography.bodySmall)
                        Switch(
                            checked = showLabel,
                            onCheckedChange = { showLabel = it },
                            modifier = Modifier.scale(0.7f)
                        )
                    }
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("Confidence", style = MaterialTheme.typography.bodySmall)
                        Switch(
                            checked = showConfidence,
                            onCheckedChange = { showConfidence = it },
                            modifier = Modifier.scale(0.7f)
                        )
                    }
                }

                Spacer(modifier = Modifier.height(8.dp))

                // Threshold Sliders
                Text(text = "Confidence: ${(confidenceThreshold * 100).toInt()}%", style = MaterialTheme.typography.bodySmall)
                Slider(
                    value = confidenceThreshold,
                    onValueChange = { ModelManager.setConfidenceThreshold(it) },
                    valueRange = 0.01f..1f,
                    modifier = Modifier.height(24.dp)
                )

                Spacer(modifier = Modifier.height(4.dp))

                Text(text = "IOU: ${(iouThreshold * 100).toInt()}%", style = MaterialTheme.typography.bodySmall)
                Slider(
                    value = iouThreshold,
                    onValueChange = { ModelManager.setIouThreshold(it) },
                    valueRange = 0.01f..1f,
                    modifier = Modifier.height(24.dp)
                )
            }

            Button(
                onClick = {
                    val exportText = detections.joinToString("\n") { det ->
                        val obb = det.obb
                        val coords = if (obb != null) {
                            "OBB(cx=${obb.cx}, cy=${obb.cy}, w=${obb.w}, h=${obb.h}, a=${obb.angle})"
                        } else {
                            "Box(l=${det.boundingBox.left}, t=${det.boundingBox.top}, r=${det.boundingBox.right}, b=${det.boundingBox.bottom})"
                        }
                        "${det.label}: ${(det.confidence * 100).toInt()}% | $coords"
                    }
                    
                    val intent = Intent(Intent.ACTION_SEND).apply {
                        type = "text/plain"
                        putExtra(Intent.EXTRA_SUBJECT, "YOLO Detection Results")
                        putExtra(Intent.EXTRA_TEXT, "Model: ${selectedModel?.name ?: "Unknown"}\n\n$exportText")
                    }
                    context.startActivity(Intent.createChooser(intent, "Export Results"))
                },
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 8.dp)
            ) {
                Text("Export Results")
            }
        }
    }
}
