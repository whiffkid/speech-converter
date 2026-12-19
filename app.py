import io
import time

import pytesseract
import streamlit as st
from docx import Document
from groq import Groq
from PIL import Image

st.set_page_config(page_title="Medical Media to Text", page_icon="🩺")
st.title("🩺 Medical Media to Text Converter")
st.write(
    "Convert **Audio** (`.opus`, `.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`) "
    "or **Images** (`.jpg`, `.jpeg`, `.png`) to text."
)

AUDIO_EXTENSIONS = ["opus", "mp3", "wav", "m4a", "ogg", "flac"]
IMAGE_EXTENSIONS = ["jpg", "jpeg", "png"]
MAX_AUDIO_MB = 25  # Groq free tier file size limit

GROQ_MODEL = "whisper-large-v3-turbo"
# Vocabulary hint: helps Whisper spell clinical terms correctly (keep it short)
MEDICAL_PROMPT = (
    "Indian English clinical dictation. Terms: BP, PR, SpO2, GRBS, ECG, ED, "
    "OPD, IV, IM, SOS, BD, TDS, OD, HS, paracetamol, pantoprazole, ondansetron."
)

api_key = st.secrets.get("GROQ_API_KEY")
if not api_key:
    api_key = st.sidebar.text_input("Groq API Key:", type="password")


def create_docx(text: str, title: str) -> io.BytesIO:
    doc = Document()
    doc.add_heading(title, level=1)
    doc.add_paragraph(text)
    doc_io = io.BytesIO()
    doc.save(doc_io)
    doc_io.seek(0)
    return doc_io


def transcribe_with_groq(file_name: str, audio_bytes: bytes, key: str) -> str:
    client = Groq(api_key=key)
    last_err = None
    for attempt in range(3):
        try:
            result = client.audio.transcriptions.create(
                file=(file_name, audio_bytes),
                model=GROQ_MODEL,
                prompt=MEDICAL_PROMPT,
                language="en",
                temperature=0,
                response_format="text",
            )
            # response_format="text" returns a plain string
            return (result if isinstance(result, str) else result.text).strip()
        except Exception as err:
            last_err = err
            msg = str(err)
            if "429" in msg or "503" in msg or "rate" in msg.lower():
                time.sleep(2 * (attempt + 1))
                continue
            raise
    raise last_err


def show_result(text: str, label: str, source_name: str, base_name: str, doc_title: str):
    st.success(f"{label} complete!")
    st.text_area("Result (you can edit before downloading)", value=text, height=250, key=f"ta_{source_name}")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="📥 Download Word (.docx)",
            data=create_docx(text, doc_title),
            file_name=f"{base_name}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    with col2:
        st.download_button(
            label="📄 Download Text (.txt)",
            data=text,
            file_name=f"{base_name}.txt",
            mime="text/plain",
        )


uploaded_file = st.file_uploader(
    "Upload audio or image file", type=AUDIO_EXTENSIONS + IMAGE_EXTENSIONS
)

if uploaded_file is not None:
    file_ext = uploaded_file.name.split(".")[-1].lower()
    base_name = uploaded_file.name.rsplit(".", 1)[0]
    state_key = f"result_{uploaded_file.name}_{uploaded_file.size}"

    # --- IMAGE OCR ---
    if file_ext in IMAGE_EXTENSIONS:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("Extract Text from Image", type="primary"):
            with st.spinner("Extracting text with OCR..."):
                try:
                    gray = image.convert("L")
                    text = pytesseract.image_to_string(gray).strip()
                    if text:
                        st.session_state[state_key] = text
                    else:
                        st.session_state.pop(state_key, None)
                        st.warning("No readable text found in this image.")
                except Exception as e:
                    st.error(f"Error extracting text: {e}")

        if state_key in st.session_state:
            show_result(
                st.session_state[state_key], "Extraction", state_key, base_name,
                f"Document - {uploaded_file.name}",
            )

    # --- AUDIO TRANSCRIPTION (Groq Whisper) ---
    elif file_ext in AUDIO_EXTENSIONS:
        st.audio(uploaded_file)
        size_mb = uploaded_file.size / (1024 * 1024)

        if st.button("Transcribe Audio", type="primary"):
            if not api_key:
                st.error("Missing Groq API Key! Add GROQ_API_KEY in Streamlit Secrets.")
            elif size_mb > MAX_AUDIO_MB:
                st.error(
                    f"File is {size_mb:.1f} MB; the limit is {MAX_AUDIO_MB} MB. "
                    "Please compress or split the audio."
                )
            else:
                with st.spinner("Transcribing clinical audio..."):
                    try:
                        start = time.time()
                        text = transcribe_with_groq(
                            uploaded_file.name, uploaded_file.getvalue(), api_key
                        )
                        if text:
                            st.session_state[state_key] = text
                            st.caption(f"Done in {time.time() - start:.1f}s")
                        else:
                            st.session_state.pop(state_key, None)
                            st.warning("No speech detected in this audio.")
                    except Exception as e:
                        st.error(f"Transcription failed: {e}")

        if state_key in st.session_state:
            show_result(
                st.session_state[state_key], "Transcription", state_key, base_name,
                f"Clinical Note - {uploaded_file.name}",
            )
