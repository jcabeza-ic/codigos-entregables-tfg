# Código de pruebas y bases de datos intermedias

Esta carpeta contiene material auxiliar generado durante el desarrollo del proyecto. Su objetivo principal es conservar la trazabilidad del proceso seguido: limpieza de datos, pruebas de extracción de información, ensayos con imágenes, generación de bases intermedias y experimentos que ayudaron a tomar decisiones técnicas durante el desarrollo de la aplicación.

A diferencia de las carpetas `backend` y `frontend`, este contenido no está planteado como un módulo directamente ejecutable de principio a fin, sino como una recopilación de scripts, notebooks, datos intermedios y pruebas exploratorias utilizadas durante el trabajo.

La carpeta se divide en varios bloques:

* `1-Limpiar bbdd/`: scripts y pruebas relacionados con la limpieza y preparación inicial de datos.
* `2- Estudio extracción ingredientes + construccion algunas bbdd útiles para este estudio/`: pruebas para extraer los nombres de los ingredientes a partir de imágenes y generar bases de datos útiles para el estudio.
* `3- Estudio subrayado en imágenes de los ingredientes dudosos/`: estudio específico para poder subrayar de forma coherente las imágenes con ingredientes problemáticas o difíciles de interpretar.
* `4- Fotos con las que hemos hecho las pruebas/`: imágenes utilizadas durante las pruebas del sistema.
* `5- Estudio preprocesado imágenes/`: ensayos de mejora, limpieza o preparación de imágenes antes del OCR.
* `6- Estudio recorte automático de la zona de ingredientes (finalmente no funcionó)/`: pruebas de localización automática de la zona de ingredientes, finalmente descartadas como solución principal.
* `7- Código Látex memoria/`: material auxiliar relacionado con la elaboración de la memoria.

El código de esta carpeta debe entenderse como material de apoyo al desarrollo y no como parte del flujo principal de ejecución de la aplicación final.
