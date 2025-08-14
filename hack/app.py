import os
from typing import List, Dict, Any
import streamlit as st
from dotenv import load_dotenv
import requests

from pdf_processing import extract_pages_from_pdfs, chunk_pages_into_passages, Chunk
from embeddings import get_embedding_model, build_embeddings_and_index
from search import search_similar_passages


def _get_hf_api_key() -> str:
	"""Resolve Hugging Face token from common env var names."""
	return (
		os.getenv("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")
		or os.getenv("HUGGING_FACE_HUB_TOKEN")
		or os.getenv("HUGGINGFACEHUB_API_TOKEN")
		or os.getenv("HUGGINGFACE_TOKEN")
		or ""
	)

# Default model; user can change this in the sidebar
HF_MODEL_ID = "studymate"


def initialize_session_state() -> None:
	"""Initialize Streamlit session state keys used across interactions."""
	if "study_mate" not in st.session_state:
		st.session_state["study_mate"] = {
			"chunks": [],
			"id_to_chunk": {},
			"faiss_index": None,
			"embedding_dim": None,
			"embedding_model_name": None,
		}


def sidebar_instructions(hf_model_id: str) -> None:
	"""Render helpful instructions in the sidebar."""
	with st.sidebar:
		st.markdown("### StudyMate")
		st.write("Upload one or more PDFs, then ask a question. StudyMate will search your PDFs and answer using grounded citations.")
		st.markdown("---")
		if _get_hf_api_key():
			st.success("✅ Hugging Face API key detected")
		else:
			st.warning("⚠️ Missing Hugging Face API key. Add HF_API_KEY to your .env file.")
		st.caption(f"Model: {hf_model_id}")
		st.markdown("---")
		st.markdown("#### Tips")
		st.write("- Larger PDFs may take longer to embed.\n- You can ask multiple questions without re-uploading.")


def generate_answer_with_hf(question: str, retrieved: List[Dict], max_new_tokens: int, temperature: float, model_id: str):
	"""Generate an answer using Hugging Face Inference API."""
	context = "\n\n".join([f"{c['chunk'].text}" for c in retrieved])
	prompt = f"Answer the question based on the following context:\n\n{context}\n\nQuestion: {question}\nAnswer:"

	headers = {
		"Authorization": f"Bearer {_get_hf_api_key()}",
		"Content-Type": "application/json",
	}
	payload = {
		"inputs": prompt,
		"parameters": {
			"max_new_tokens": max_new_tokens,
			"temperature": temperature
		}
	}
	response = requests.post(
		f"https://api-inference.huggingface.co/models/{model_id}",
		headers=headers,
		json=payload
	)
	if response.status_code != 200:
		raise RuntimeError(f"Hugging Face API error: {response.text}")

	data = response.json()
	answer = data[0]['generated_text'] if isinstance(data, list) else data.get("generated_text", "")
	return answer, retrieved


def main() -> None:
	"""Streamlit entrypoint for StudyMate."""
	st.set_page_config(page_title="StudyMate - PDF Q&A", page_icon="📚", layout="wide")
	load_dotenv()
	initialize_session_state()

	# Sidebar model selection
	hf_model_id = st.sidebar.text_input("HF model id", value=HF_MODEL_ID, help="Hugging Face text-generation model repo id")
	sidebar_instructions(hf_model_id)

	st.title("📚 StudyMate: Ask Questions About Your PDFs")
	st.caption("An AI-powered academic assistant that answers with citations from your PDFs.")

	uploaded_files = st.file_uploader(
		"Upload one or more PDF files", type=["pdf"], accept_multiple_files=True
	)

	col_a, col_b = st.columns([1, 2])
	with col_a:
		chunk_size = st.number_input("Chunk size (approx. tokens)", min_value=200, max_value=1200, value=500, step=50)
		chunk_overlap = st.number_input("Chunk overlap (tokens)", min_value=0, max_value=400, value=50, step=10)
	with col_b:
		embedding_model_name = st.selectbox(
			"Embedding model",
			options=["sentence-transformers/all-MiniLM-L6-v2"],
			index=0,
		)

	build_index_clicked = st.button("Build Knowledge Base from PDFs", type="primary", use_container_width=True)

	if build_index_clicked:
		if not uploaded_files:
			st.error("Please upload at least one PDF to build the knowledge base.")
		else:
			try:
				pdf_inputs = [(uf.name, uf.getvalue()) for uf in uploaded_files]
				with st.status("Extracting text from PDFs...", expanded=False):
					pages = extract_pages_from_pdfs(pdf_inputs)
				with st.status("Chunking pages into passages...", expanded=False):
					chunks = chunk_pages_into_passages(
						pages, chunk_size_tokens=int(chunk_size), overlap_tokens=int(chunk_overlap)
					)
				with st.status("Building FAISS index...", expanded=False):
					embedding_model = get_embedding_model(embedding_model_name)
					faiss_index, id_to_chunk, embedding_dim = build_embeddings_and_index(chunks, embedding_model)

				st.session_state["study_mate"]["chunks"] = chunks
				st.session_state["study_mate"]["id_to_chunk"] = id_to_chunk
				st.session_state["study_mate"]["faiss_index"] = faiss_index
				st.session_state["study_mate"]["embedding_dim"] = embedding_dim
				st.session_state["study_mate"]["embedding_model_name"] = embedding_model_name

				st.success(f"Knowledge base created with {len(chunks)} passages.")
			except Exception as exc:
				st.error(f"Failed to build index: {exc}")

	st.markdown("---")
	st.subheader("Ask a question")
	user_question = st.text_input(
		"Your question",
		placeholder="e.g., What are the main findings in the methodology section?",
	)

	col1, col2 = st.columns([1, 1])
	with col1:
		top_k = st.slider("Top K passages to retrieve", min_value=3, max_value=15, value=6, step=1)
	with col2:
		ask_clicked = st.button("Ask", type="secondary", use_container_width=True)

	with st.expander("Advanced generation settings"):
		gen_col1, gen_col2 = st.columns(2)
		with gen_col1:
			max_new_tokens = st.slider("Max new tokens", min_value=64, max_value=1024, value=256, step=32)
		with gen_col2:
			temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)

	if ask_clicked:
		kb = st.session_state.get("study_mate", {})
		if not kb.get("faiss_index"):
			st.error("Please upload PDFs and build the knowledge base first.")
		elif not user_question.strip():
			st.error("Please enter a question.")
		else:
			try:
				embedding_model = get_embedding_model(kb.get("embedding_model_name") or embedding_model_name)
				with st.status("Searching relevant passages...", expanded=False):
					results = search_similar_passages(
						faiss_index=kb["faiss_index"],
						query=user_question,
						embedding_model=embedding_model,
						id_to_chunk=kb["id_to_chunk"],
						top_k=int(top_k),
					)

				with st.status("Generating answer with Hugging Face...", expanded=False):
					answer, used_sources = generate_answer_with_hf(
						question=user_question,
						retrieved=results,
						max_new_tokens=int(max_new_tokens),
						temperature=float(temperature),
						model_id=hf_model_id,
					)

				st.markdown("### Answer")
				st.write(answer)

				with st.expander("References"):
					for idx, item in enumerate(used_sources, start=1):
						chunk: Chunk = item["chunk"]
						score: float = item["score"]
						st.markdown(
							f"{idx}. {chunk.source_file} — page {chunk.page_number} — chunk {chunk.chunk_index} (score: {score:.3f})"
						)
						st.caption(chunk.text[:500] + ("..." if len(chunk.text) > 500 else ""))
			except Exception as exc:
				st.error(f"Failed to answer question: {exc}")


if __name__ == "__main__":
	main()
