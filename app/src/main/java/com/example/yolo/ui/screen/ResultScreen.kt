package com.example.yolo.ui.screen

import android.graphics.Bitmap
import android.graphics.BitmapFactory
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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.ultralytics.yolo.YOLO
import com.ultralytics.yolo.YOLOTask
import com.example.yolo.manager.ModelManager
import com.example.yolo.model.Detection
import com.example.yolo.utils.YoloUtils
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ResultScreen(
    imagePath: String,
    onBack: () -> Unit
) {
    val context = LocalContext.current
    val coroutineScope = rememberCoroutineScope()
    val selectedModel by ModelManager.selectedModel.collectAsStateWithLifecycle()
    val confidenceThreshold by ModelManager.confidenceThreshold.collectAsStateWithLifecycle()
    val iouThreshold by ModelManager.iouThreshold.collectAsStateWithLifecycle()
    
    var detections by remember { mutableStateOf<List<Detection>>(emptyList()) }
    var resultBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var maskBitmap by remember { mutableStateOf<Bitmap?>(null) }
    
    val predictor = remember(selectedModel) { 
        selectedModel?.let { config ->
            try {
                Log.d("ResultScreen", "Loading model: ${config.name}")
                YOLO.create(context, config.name, config.task)
            } catch (e: Exception) {
                Log.e("ResultScreen", "Failed to load model", e)
                null
            }
        }
    }

    // Apply thresholds when they change
    LaunchedEffect(predictor, confidenceThreshold, iouThreshold) {
        predictor?.let {
            it.setConfidenceThreshold(confidenceThreshold.toDouble())
            it.setIouThreshold(iouThreshold.toDouble())
        }
    }

    LaunchedEffect(imagePath, predictor, confidenceThreshold, iouThreshold) {
        coroutineScope.launch(Dispatchers.Default) {
            try {
                Log.d("ResultScreen", "Loading image: $imagePath")
                val bitmap = BitmapFactory.decodeFile(imagePath)
                if (bitmap != null) {
                    Log.d("ResultScreen", "Running inference on static image...")
                    val result = predictor?.predict(bitmap, bitmap.width, bitmap.height)
                    withContext(Dispatchers.Main) {
                        resultBitmap = bitmap
                        result?.let {
                            detections = YoloUtils.mapResult(it)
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
                    .weight(2f),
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
                                if (detection.obb != null) {
                                    val poly = detection.obb.toPolygon()
                                    val path = Path().apply {
                                        val p0 = poly[0]
                                        moveTo(p0.x * size.width, p0.y * size.height)
                                        for (i in 1 until poly.size) {
                                            lineTo(poly[i].x * size.width, poly[i].y * size.height)
                                        }
                                        close()
                                    }
                                    drawPath(path = path, color = Color.Red, style = Stroke(width = 4.dp.toPx()))
                                } 
                                else if (detection.probs == null) {
                                    val rect = detection.boundingBox
                                    drawRect(
                                        color = Color.Red,
                                        topLeft = Offset(rect.left * size.width, rect.top * size.height),
                                        size = Size((rect.right - rect.left) * size.width, (rect.bottom - rect.top) * size.height),
                                        style = Stroke(width = 4.dp.toPx())
                                    )
                                }

                                detection.keypoints?.let { kp ->
                                    kp.xyn.forEachIndexed { i, point ->
                                        if (kp.conf[i] > 0.5f) {
                                            drawCircle(
                                                color = Color.Green,
                                                radius = 6.dp.toPx(),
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

            LazyColumn(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .padding(8.dp)
            ) {
                items(detections) { detection ->
                    DetectionItem(detection)
                }
            }

            Button(
                onClick = { /* Export Logic */ },
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp)
            ) {
                Text("Export Result")
            }
        }
    }

    DisposableEffect(predictor) {
        onDispose {
            predictor?.close()
        }
    }
}

@Composable
fun DetectionItem(detection: Detection) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(8.dp),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(text = detection.label, style = MaterialTheme.typography.bodyLarge)
        Text(
            text = "${(detection.confidence * 100).toInt()}%",
            color = Color.Blue,
            style = MaterialTheme.typography.bodyMedium
        )
    }
}
