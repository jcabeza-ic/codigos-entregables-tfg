# Frontend

Esta carpeta contiene el frontend de la aplicación. La interfaz se encuentra en la carpeta `www`, que incluye el archivo principal `index.html`.

El frontend puede probarse de dos formas:

1. Abriendo directamente `www/index.html` desde un navegador.
2. Instalando el archivo `app-debug.apk` en un dispositivo Android.

Para que el análisis funcione correctamente, el backend debe estar activo y accesible desde la URL configurada en el frontend.

## Uso directo desde navegador

Abrir el archivo:

```bash
www/index.html
```

Esta opción permite probar la interfaz sin necesidad de instalar la aplicación en Android.

## Uso en Android

El archivo APK incluido en esta carpeta es:

```bash
app-debug.apk
```

Este archivo puede instalarse en un dispositivo Android para probar la aplicación como app móvil.

## Reconstrucción del proyecto con Capacitor

En caso de que el proyecto Android dé problemas al cambiar de equipo o entorno, puede reconstruirse desde cero con Capacitor siguiendo estos pasos.

### 1. Creación y preparación del proyecto

Desde la carpeta donde se encuentra este README:

```bash

# Inicializar el proyecto Node
npm init -y
```

### 2. Instalación de Capacitor

```bash
# Instalar Capacitor y su herramienta de comandos
npm install @capacitor/core @capacitor/cli

# Inicializar Capacitor
npx cap init
```

Durante la inicialización se debe indicar el nombre de la aplicación y un identificador de paquete válido.

Después de este paso, debe crearse la carpeta `www` y copiar dentro el archivo `index.html` del frontend.

### 3. Instalación de plugins y soporte Android

```bash
# Instalar los plugins utilizados por la aplicación
npm install @capacitor/filesystem @capacitor/app

# Instalar el soporte de Capacitor para Android
npm install @capacitor/android

# Añadir la plataforma Android
npx cap add android

# Sincronizar el código web con el proyecto Android
npx cap sync
```

### 4. Apertura en Android Studio

```bash
# Abrir el proyecto Android generado
npx cap open android
```

Desde Android Studio puede compilarse de nuevo la aplicación y generarse un APK actualizado.

## Contenido principal

* `www/`: contiene el frontend web, principalmente `index.html`.
* `android/`: proyecto Android generado mediante Capacitor.
* `app-debug.apk`: APK ya generado para instalar y probar la aplicación en Android.
* `capacitor.config.json`: configuración de Capacitor.
* `package.json` y `package-lock.json`: dependencias y configuración del proyecto.
