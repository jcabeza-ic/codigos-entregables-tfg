# Recorte automático de ingredientes — versión final probada

## Qué se ha cambiado respecto a la versión anterior

El problema de la pasada anterior era que la binarización se estaba usando como base demasiado pronto. Eso destruía letras pequeñas, brillos y texto en etiquetas curvas. En esta versión la binarización **no decide el recorte**: se guarda como salida auxiliar para revisar/OCR posterior, pero la detección se hace con una mezcla de:

1. OCR sobre escala de grises/CLAHE, sin binarización destructiva.
2. Orientación gruesa 0/90/180/270 por puntuación OCR y vocabulario INCI.
3. Máscaras suaves de texto con blackhat/tophat + adaptive threshold solo para encontrar bloques, no para recortar la imagen final.
4. Búsqueda de anclas multilingües: `ingredients`, `ingredientes`, `ingrédients`, `INCI`, `composition`, etc.
5. Vocabulario INCI/químico: `aqua`, `glycerin`, `sodium`, `parfum`, `linalool`, `dimethicone`, etc.
6. Penalización de códigos de barras, lotes, webs, fechas y bloques numéricos.
7. Deskew fino conservador: solo rota si encuentra suficiente evidencia de líneas horizontales inclinadas. Si no, no toca la imagen.

## Carpetas generadas

- `crops_color/`: recortes finales en color. Esta es la salida principal.
- `preprocessed_gray/`: recorte en gris con contraste local suave.
- `binary/`: binarización auxiliar, no destructiva para el pipeline.
- `debug/`: visualización de líneas detectadas y caja seleccionada.
- `results.csv`: métricas por imagen: rotación, score, calidad, caja, texto OCR de vista previa y señales encontradas.
- `contact_sheet_crops.jpg`: mosaico de los recortes finales.
- `contact_sheet_binary.jpg`: mosaico de binarizaciones auxiliares.
- `contact_sheet_debug.jpg`: mosaico de debug.

## Ejecución

```bash
python ingredient_cropper.py --input fotos --output salida
```

Para imágenes muy grandes o textos muy pequeños:

```bash
python ingredient_cropper.py --input fotos --output salida --proc-max-side 1300 --timeout-per-image 180
```

El script procesa carpetas lanzando un proceso limpio por imagen. Esto evita cuelgues o degradación por acumulación de llamadas a Tesseract/OpenCV.

## Resultado honesto de esta tanda

En la revisión visual de los 36 ficheros, la mayoría de recortes han quedado utilizables. Hay casos que siguen necesitando revisión manual porque la foto no contiene claramente la zona de ingredientes, está muy borrosa, tiene brillo fuerte, está demasiado curvada o el OCR no puede distinguir bien el texto. En concreto, las imágenes tipo `etiqueta11` y `etiqueta17` parecen no mostrar una zona de ingredientes legible en la propia foto, por lo que ningún algoritmo fiable puede inventar ese recorte.

La recomendación realista es: usar este script como automático de primera pasada y revisar las filas marcadas como `CHECK` o `REVIEW` en `results.csv`. Si se quiere pasar de “muy aceptable” a “casi perfecto”, haría falta etiquetar manualmente unas 20-30 cajas correctas y entrenar un detector YOLO/RT-DETR específico para “ingredient panel”. Con solo fotos sin cajas de referencia, el enfoque heurístico + OCR es el máximo razonable.
