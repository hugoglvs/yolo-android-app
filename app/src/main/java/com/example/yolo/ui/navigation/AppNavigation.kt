package com.example.yolo.ui.navigation

import androidx.compose.runtime.Composable
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import com.example.yolo.ui.screen.CaptureScreen
import com.example.yolo.ui.screen.ResultScreen
import com.example.yolo.ui.screen.SettingsScreen
import java.net.URLEncoder
import java.nio.charset.StandardCharsets

@Composable
fun AppNavigation() {
    val navController = rememberNavController()

    NavHost(navController = navController, startDestination = "capture") {
        composable("capture") {
            CaptureScreen(
                onNavigateToSettings = { navController.navigate("settings") },
                onNavigateToResult = { imagePath ->
                    val encodedPath = URLEncoder.encode(imagePath, StandardCharsets.UTF_8.toString())
                    navController.navigate("result/$encodedPath")
                }
            )
        }
        composable("settings") {
            SettingsScreen(onBack = { navController.popBackStack() })
        }
        composable(
            route = "result/{imagePath}",
            arguments = listOf(navArgument("imagePath") { type = NavType.StringType })
        ) { backStackEntry ->
            val imagePath = backStackEntry.arguments?.getString("imagePath") ?: ""
            ResultScreen(
                imagePath = imagePath,
                onBack = { navController.popBackStack() }
            )
        }
    }
}
