plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "app.pixverseclean"
    compileSdk = 34

    defaultConfig {
        applicationId = "app.pixverseclean"
        minSdk = 29
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
        // OpenCV rất nặng: chỉ đóng gói arm64 (hầu hết điện thoại hiện nay)
        ndk { abiFilters += listOf("arm64-v8a") }
    }

    buildTypes {
        release { isMinifyEnabled = false }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    // model ONNX nằm trong assets: không nén để nạp nhanh
    androidResources { noCompress += "onnx" }
}

dependencies {
    implementation("org.opencv:opencv:4.9.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    implementation("androidx.core:core-ktx:1.13.1")
}
