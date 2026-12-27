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

## V2: el clasificador como personaje

La v1 ponía los efectos encima de la imagen. En la v2 cada toma tiene un objetivo marcado a mano (`shots.py`) y el overlay reacciona a él: busca, fija, sigue, lee, pierde el objetivo y lleva su identidad a la toma siguiente.

- `shots.py`: tomas, cajas clave del objetivo (en 640x360) y corrección de color por toma.
- `fx/segment.py`: silueta del objetivo. `subject_mask` usa el color dentro y fuera de la caja; `bright_blob` encuentra aves blancas por su propia blancura.
- `fx/track.py`: seguimiento de puntos (Lucas-Kanade) con arranque por desplazamiento de cámara.
- `fx/hud.py`: retícula con muelle, rastreadores pegados al sujeto, malla de triángulos, censo de agua (`Census`) y fichas de lo atrapado (`Dossier`).
- `fx/mosh.py` (`Mosh2`): datamosh con residuo; en los cortes se suelta el fotograma clave y la imagen nueva "cura" por bloques desde el objetivo.
- `fx/story.py`: fases de cada toma. `render2.py`: ensamblaje. `mux2.py`: audio.
- `keysheet.py` y `trackcheck.py`: hojas para marcar cajas y revisar siluetas.

Render: `python3 render2.py finca --out finca.mp4 && python3 mux2.py finca finca.mp4 finca_v2.mp4`.
