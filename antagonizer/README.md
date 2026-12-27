# antagonizer: estilo "ANTAGONÏZER" sobre clips propios

Pipeline en Python (numpy + Pillow) con ffmpeg por pipes. Cada clip se procesa de forma independiente.

- `fx/grade.py`: gradación monocroma de negros aplastados y hombro suave en luces; viñeta, grano, fundidos.
- `fx/vector.py`: "vectorización" artística: relleno plano posterizado + líneas de contorno y borde.
- `fx/overlay.py`: cajas de "detección" inventadas (solo recurso gráfico), con ID numérico y líneas finas.
- `fx/mosh.py`: datamosh simulado: vectores de movimiento por bloque del material nuevo empujan la imagen vieja.
- `fx/glitch.py`: losas grises, desgarros horizontales, bloques congelados.
- `fx/director.py`: línea de tiempo "espontánea" (ráfagas de mosh, vector, glitch, densidad de cajas), determinista por semilla.
- `fx/pipeline.py`: composición por fotograma. `render.py`: render por clip. `mux.py`: audio ambiente de la fuente.

Pruebas: `python3 -m pytest tests`. Render: `python3 render.py rio|fuego|finca`.
