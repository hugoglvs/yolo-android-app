package com.example.yolo.ui.screen

import android.Manifest
import android.graphics.Bitmap
import android.graphics.Paint
import android.util.Log
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.compose.ui.graphics.asImageBitmap
import com.ultralytics.yolo.YOLO
import com.ultralytics.yolo.YOLOTask
import com.ultralytics.yolo.Predictor
import com.ultralytics.yolo.YOLOResult
import com.ultralytics.yolo.toAABB
import com.example.yolo.domain.DefaultYoloDomainHandler
import com.example.yolo.domain.YoloDomainHandler
import com.example.yolo.manager.CameraManager
import com.example.yolo.manager.ModeManager
import com.example.yolo.manager.ModelManager
import com.example.yolo.model.AppMode
import com.example.yolo.model.Detection
import com.example.yolo.utils.YoloUtils
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
fun CaptureScreen(
    onNavigateToSettings: () -> Unit,
    onNavigateToResult: (String) -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val coroutineScope = rememberCoroutineScope()

    val mode by ModeManager.mode.collectAsStateWithLifecycle()
    val selectedModel by ModelManager.selectedModel.collectAsStateWithLifecycle()
    val confidenceThreshold by ModelManager.confidenceThreshold.collectAsStateWithLifecycle()
    val iouThreshold by ModelManager.iouThreshold.collectAsStateWithLifecycle()

    var detections by remember { mutableStateOf<List<Detection>>(emptyList()) }
    var currentMask by remember { mutableStateOf<Bitmap?>(null) }
    var isProcessing by remember { mutableStateOf(false) }
    
    val cameraManager = remember { CameraManager(context) }
    
    // Default model if none selected
    LaunchedEffect(Unit) {
        if (selectedModel == null) {
            val models = context.assets.list("")?.filter { it.endsWith(".tflite") } ?: emptyList()
            if (models.isNotEmpty()) {
                ModelManager.setModel(models.first())
            }
        }
    }
    
    val predictor = remember(selectedModel) { 
        selectedModel?.let { config ->
            try {
                Log.d("CaptureScreen", "Loading model: ${config.name} with task: ${config.task}")
                YOLO.create(context, config.name, config.task)
            } catch (e: Exception) {
                Log.e("CaptureScreen", "Failed to load model", e)
                null
            }
        }
    }

    // Always use the latest predictor instance in the analyzer callback to avoid closed interpreter crash
    val currentPredictor by rememberUpdatedState(predictor)

    // Apply thresholds when they change
    LaunchedEffect(predictor, confidenceThreshold, iouThreshold) {
        predictor?.let {
            it.setConfidenceThreshold(confidenceThreshold.toDouble())
            it.setIouThreshold(iouThreshold.toDouble())
        }
    }
    
    val domainHandler: YoloDomainHandler = remember { DefaultYoloDomainHandler() }

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { isGranted ->
        if (!isGranted) {
            Toast.makeText(context, "Camera permission required", Toast.LENGTH_SHORT).show()
        }
    }

    LaunchedEffect(Unit) {
        permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    Box(modifier = Modifier.fillMaxSize()) {
        AndroidView(
            factory = { ctx ->
                PreviewView(ctx).apply {
                    cameraManager.startCamera(this, lifecycleOwner) { imageProxy ->
                        if (ModeManager.mode.value == AppMode.LIVE && !isProcessing) {
                            isProcessing = true
                            val bitmap = YoloUtils.imageProxyToBitmap(imageProxy)
                            coroutineScope.launch(Dispatchers.Default) {
                                try {
                                    // rotateForCamera = false because YoloUtils already rotated the bitmap
                                    val result = currentPredictor?.predict(bitmap, bitmap.width, bitmap.height, rotateForCamera = false)
                                    withContext(Dispatchers.Main) {
                                        result?.let {
                                            val mapped = YoloUtils.mapResult(it)
                                            detections = mapped
                                            currentMask = it.masks?.combinedMask
                                            domainHandler.onDetection(mapped)
                                        }
                                    }
                                } finally {
                                    isProcessing = false
                                }
                            }
                        }
                        imageProxy.close()
                    }
                }
            },
            modifier = Modifier.fillMaxSize()
        )

        // Overlay for masks
        currentMask?.let { mask ->
            androidx.compose.foundation.Image(
                bitmap = mask.asImageBitmap(),
                contentDescription = null,
                modifier = Modifier.fillMaxSize(),
                alpha = 0.5f,
                contentScale = androidx.compose.ui.layout.ContentScale.FillBounds
            )
        }

        // Overlay for bounding boxes, paths and keypoints
        if (mode == AppMode.LIVE) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                detections.forEach { detection ->
                    var topY = 0f
                    var leftX = 0f

                    // 1. Draw OBB
                    if (detection.obb != null) {
                        val poly = detection.obb.toPolygon()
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
                    }

                    // 3. Draw Labels next to box
                    if (detection.probs != null) {
                        topY = 40.dp.toPx()
                        leftX = 20.dp.toPx()
                    }
                    
                    drawContext.canvas.nativeCanvas.apply {
                        val text = "${detection.label} ${(detection.confidence * 100).toInt()}%"
                        val paint = Paint().apply {
                            color = Color.Red.toArgb()
                            textSize = 14.sp.toPx()
                            isFakeBoldText = true
                        }
                        drawText(text, leftX, topY - 5.dp.toPx(), paint)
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

        // Top UI
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Live Mode", color = Color.White)
                Switch(
                    checked = mode == AppMode.LIVE,
                    onCheckedChange = { isChecked ->
                        ModeManager.setMode(if (isChecked) AppMode.LIVE else AppMode.CAPTURE)
                        if (!isChecked) {
                            detections = emptyList()
                            currentMask = null
                        }
                    },
                    modifier = Modifier.padding(start = 8.dp)
                )
            }
            IconButton(onClick = onNavigateToSettings) {
                Icon(Icons.Default.Settings, contentDescription = "Settings", tint = Color.White)
            }
        }

        // Bottom UI
        if (mode == AppMode.CAPTURE) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .align(Alignment.BottomCenter)
                    .padding(32.dp),
                horizontalArrangement = Arrangement.Center,
                verticalAlignment = Alignment.CenterVertically
            ) {
                val galleryLauncher = rememberLauncherForActivityResult(
                    ActivityResultContracts.GetContent()
                ) { uri ->
                    uri?.let {
                        Log.d("CaptureScreen", "Image selected from gallery: $uri")
                        coroutineScope.launch(Dispatchers.Default) {
                            try {
                                val inputStream = context.contentResolver.openInputStream(uri)
                                val bitmap = android.graphics.BitmapFactory.decodeStream(inputStream)
                                if (bitmap != null) {
                                    val result = predictor?.predict(bitmap, bitmap.width, bitmap.height)
                                    withContext(Dispatchers.Main) {
                                        val mappedDetections = result?.let { YoloUtils.mapResult(it) } ?: emptyList()
                                        domainHandler.onResultGenerated(bitmap, mappedDetections)
                                        val cacheFile = java.io.File(context.cacheDir, "imported_result.jpg")
                                        cacheFile.outputStream().use { 
                                            bitmap.compress(Bitmap.CompressFormat.JPEG, 100, it) 
                                        }
                                        onNavigateToResult(cacheFile.absolutePath)
                                    }
                                }
                            } catch (e: Exception) {
                                Log.e("CaptureScreen", "Error processing gallery image", e)
                            }
                        }
                    }
                }

                IconButton(
                    onClick = { galleryLauncher.launch("image/*") },
                    modifier = Modifier.padding(end = 16.dp)
                ) {
                    androidx.compose.material3.Icon(
                        imageVector = Icons.Default.Add,
                        contentDescription = "Import from Gallery",
                        tint = Color.White
                    )
                }

                Button(
                    onClick = {
                        Log.d("CaptureScreen", "Capture button clicked")
                        cameraManager.takePhoto { imageProxy ->
                            Log.d("CaptureScreen", "Photo captured, format: ${imageProxy.format}")
                            val bitmap = YoloUtils.imageProxyToBitmap(imageProxy)
                            coroutineScope.launch(Dispatchers.Default) {
                                try {
                                    Log.d("CaptureScreen", "Running inference...")
                                    val result = predictor?.predict(bitmap, bitmap.width, bitmap.height)
                                    withContext(Dispatchers.Main) {
                                        Log.d("CaptureScreen", "Inference complete, navigating...")
                                        val mappedDetections = result?.let { YoloUtils.mapResult(it) } ?: emptyList()
                                        domainHandler.onResultGenerated(bitmap, mappedDetections)
                                        
                                        val cacheFile = java.io.File(context.cacheDir, "captured_result.jpg")
                                        cacheFile.outputStream().use { 
                                            bitmap.compress(Bitmap.CompressFormat.JPEG, 100, it) 
                                        }
                                        
                                        onNavigateToResult(cacheFile.absolutePath)
                                        imageProxy.close()
                                    }
                                } catch (e: Exception) {
                                    Log.e("CaptureScreen", "Error during capture inference", e)
                                    imageProxy.close()
                                }
                            }
                        }
                    }
                ) {
                    Text("Capture")
                }
            }
        }
    }

    DisposableEffect(predictor) {
        onDispose {
            Log.d("CaptureScreen", "Disposing predictor")
            predictor?.close()
        }
    }
}
