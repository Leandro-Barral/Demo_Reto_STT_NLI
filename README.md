# Demo local de STT + NLI

Prueba de concepto individual de una parte del flujo de ingesta de documentos:
transcribir audio/video, comparar una carga nueva con documentos previos y
mostrar posibles contradicciones para revisión humana.

## Qué hace

- Lee referencias sintéticas en TXT UTF-8 y procesa audio/video en español.
- Transcribe audio localmente con Faster-Whisper y conserva timestamps.
- Compara cada documento con los anteriores de la sesión.
- Muestra solo pares clasificados como `contradiction` con confianza mayor a
  97%; muestra el conteo en verde cuando es cero y en rojo cuando es mayor.
- Detecta una carga repetida por SHA-256, cancela su procesamiento y avisa.
- El botón **Reiniciar demo** borra la colección de la sesión.

Los archivos y las transcripciones se conservan solo en memoria durante la
sesión de Streamlit: no se escriben a disco ni a una base de datos. No se envía
contenido a servicios externos. La primera ejecución descarga los pesos
públicos; después, la inferencia corre localmente en CPU.

## Tecnologías

- Python 3.12 y [uv](https://docs.astral.sh/uv/)
- [Streamlit](https://streamlit.io/) para la interfaz local
- [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) y FFmpeg para STT
- [Transformers](https://huggingface.co/docs/transformers/) y PyTorch para NLI
- `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` como clasificador multilingüe NLI

El selector de STT permite elegir Whisper `base` (más rápido, predeterminado) o
`small` (más lento y normalmente más preciso).

La selección de pares usa coincidencia léxica sencilla en memoria; no hay
embeddings ni base vectorial. El 97% es el umbral de salida del clasificador, no
una garantía de que la contradicción sea real. Revisa siempre los pares.

## Requisitos

- Windows y Python 3.12.
- [uv](https://docs.astral.sh/uv/getting-started/installation/).
- Internet la primera vez para instalar dependencias y descargar los modelos.
- CPU; para el modelo NLI se recomienda contar con varios GB de RAM.

## Instalación y ejecución en PowerShell

Desde esta carpeta:

```powershell
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py
```

Abre la dirección local que muestra Streamlit, normalmente
`http://localhost:8501`. Los pesos de Whisper `base` y NLI se descargan la
primera vez y quedan en la caché local de Hugging Face.

## Probar la comparación

1. Carga `samples\politica_vacaciones_sintetica.txt`. Se agrega como referencia;
   como es el primer documento, no se compara y el conteo queda en cero.
2. Carga `samples\vacaciones_5_dias.wav`. Whisper lo transcribe y NLI lo compara
   con la política; debería aparecer una contradicción con confianza superior
   al umbral.
3. Vuelve a cargar exactamente el mismo WAV sin reiniciar: la app cancela la
   carga duplicada y mantiene la colección sin cambios.
4. Pulsa **Reiniciar demo** para limpiar la sesión.

Para una transcripción más larga, carga primero la política TXT y luego
`samples\actualizacion_vacaciones_contexto.wav` (unos 37 segundos). El audio
habla de una **propuesta** de cambio; el modelo puede clasificarla como neutral
frente a la política vigente.

### Archivos sintéticos de prueba

`samples\formatos\` contiene un archivo de prueba para cada formato aceptado:
TXT, WAV, MP3, M4A, AAC, FLAC, OGG, MP4, MOV, M4V y WEBM. Todos contienen el mismo
texto/pista de voz sintéticos; los videos usan una imagen negra fija.

## Pruebas automáticas

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -p "test_*.py" -v
```

## Límites deliberados

- Solo se leen archivos TXT; no se ingieren PDF ni DOCX.
- La selección de candidatos es léxica y puede pasar por alto relaciones
  expresadas con palabras distintas.
- NLI puede omitir conflictos o producir falsos positivos, incluso con
  confianza alta. El resultado es una ayuda para revisión humana, no una
  decisión automática.
- No incluye LangGraph, almacenamiento persistente, embeddings, OCR ni RAG.
