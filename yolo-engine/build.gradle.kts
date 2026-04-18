plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.ultralytics.yolo"
    compileSdk = 34

    defaultConfig {
        minSdk = 24
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_1_8
        targetCompatibility = JavaVersion.VERSION_1_8
    }
    kotlinOptions {
        jvmTarget = "1.8"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.12.0")
    implementation("androidx.appcompat:appcompat:1.6.1")
    implementation("androidx.collection:collection-ktx:1.4.0")
    
    // CameraX
    implementation("androidx.camera:camera-core:1.3.1")
    
    // TFLite
    api("org.tensorflow:tensorflow-lite:2.14.0")
    api("org.tensorflow:tensorflow-lite-gpu-api:2.14.0")
    api("org.tensorflow:tensorflow-lite-gpu:2.14.0")
    api("org.tensorflow:tensorflow-lite-support:0.4.4")
    api("org.tensorflow:tensorflow-lite-metadata:0.4.4")
    
    // YAML
    implementation("org.yaml:snakeyaml:2.2")

    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.5")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.5.1")
}
