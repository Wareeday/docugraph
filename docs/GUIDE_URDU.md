# DocuGraph: Step-by-step guide (Roman Urdu)

## Din 1: Chalao aur samjho
1. `pip install -r requirements.txt`, Tesseract install karo, `.env` mein free Groq key daalo (console.groq.com).
2. `python -m unittest discover -s tests -v` (15 tests, bina key ke chalte hain).
3. `python scripts/make_sample_pdf.py` phir `streamlit run app/streamlit_app.py`. Sample PDF upload karo.
4. Sawal poochho: "How many days of notice does Northwind need to give to terminate, and which company guarantees Halcyon's obligations?" Citation pe click karo, page par highlighted box dikhna chahiye.
5. Agar kuch fail ho to error message padho: auth error foran dikhta hai (jaise tumhare Verified Table QA mein 401 wala masla tha).

## Din 2: Apne real documents par try karo
- 3-5 public PDFs lo: ek scanned (phone se photo ya scan wali), ek table-heavy annual report, ek contract/policy. Sensitive ya private documents upload mat karo.
- Har PDF mein dekho: OCR sahi hai? Tables markdown mein aa rahe hain? Kahan fail hota hai? Ye failures likhte jao, yehi README ki "Limitations" banenge.
- Arabic documents ke liye `OCR_LANG=eng+ara` (Docker image mein Arabic Tesseract data shamil hai). KSA employers ke liye ye bara plus hai.

## Din 3: Evaluation (sabse zaroori)
1. `eval/qa_set.jsonl` mein apne documents ke 25-40 sawal likho (kuch multi-hop, kuch table, kuch aise jinka jawab document mein nahi).
2. `python -m docugraph.eval.run_eval --doc-id <id>` chalao, `eval/report.md` banegi.
3. Jo numbers aayein wohi likho, chahe hybrid vector se behtar na ho. Tumhara CV style (negative results bhi report karna) yahi hai aur interviewers isay pasand karte hain.

## Din 4: Deploy
- Qdrant Cloud free cluster, phir Hugging Face Space (Docker) par UI, `GROQ_API_KEY` secret mein.
- Chhoti demo video (2 min): upload, multi-hop sawal, highlighted citation, eval table.
- GitHub repo mein README, architecture diagram, eval report aur demo link rakho.

## CV bullets (numbers apne eval se bharna, abhi in ko copy mat karna)
- Built DocuGraph, a document-intelligence system for scanned PDFs and tables: OCR, layout-aware table extraction, hybrid vector + knowledge-graph retrieval (Qdrant, NetworkX, Groq) with page/bounding-box visual citations.
- Evaluated vector-only vs hybrid retrieval on [N] questions: answer accuracy [X]% vs [Y]%, faithfulness [A] vs [B], citation page recall [C]; documented failure cases (borderless tables, scanned tables).
- Shipped FastAPI + Streamlit services with Docker, API-key auth, upload validation and fail-fast error handling; deployed on [platform].

## Interview mein ye sawal aayenge
- Graph kyun? Kab help nahi karta? (jawab: multi-hop; single-fact sawalon mein vector kaafi hai, eval table dikhao)
- Faithfulness kaise measure ki? (claims decompose, judge, supported/total; judge LLM ki limitation)
- Scanned tables ka kya? (honest jawab: abhi OCR text hi, upgrade: Docling ya vision model)
- Hallucination kaise rokte ho? (context-only prompt, exact "not found" reply, citations, abstain test question)
