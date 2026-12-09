import json
import re
from pathlib import Path

# --- DOCKER PATH FIX ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Configuration
MIN_CHUNK_LEN = 120      # Drop chunks shorter than this (kills TOC entries & footnotes)
MAX_CHUNK_LEN = 1500     # Split chunks longer than this (saves them from 256-token truncation)
OVERLAP_LEN = 200        # Overlap when splitting long chunks

def clean_text(text):
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'Contents\s*\n\s*ARTICLES\s*\([ivx]+\)', '', text)
    text = re.sub(r'\bARTICLES\b', '', text)
    text = re.sub(r'\bContents\b', '', text)
    lines = [line.strip() for line in text.split('\n')]
    cleaned_lines = [line for line in lines if not re.fullmatch(r'\d{1,4}', line)]
    return '\n'.join(cleaned_lines)

def is_toc_chunk(chunk):
    if chunk["metadata"].get("doc_type") != "constitution":
        return False
    text = chunk["text"].strip()
    if len(text) < 150 and re.match(r'^\d+[A-Z]?\.\s+[A-Z][^.]*\.?$', text):
        return True
    return False

def is_noise_chunk(chunk):
    text = chunk["text"].strip()
    
    # 1. Too short to be useful
    if len(text) < MIN_CHUNK_LEN:
        return True
        
    # 2. Amendment footnotes
    if re.match(r'^\d+\.\s+(Subs\.|Ins\.|Omitted|Repealed|w\.e\.f)', text):
        if len(text) < 200:
            return True
            
    # 3. TOC lines that slipped through (e.g., "7. Certain legitimate uses ..... 5")
    if re.match(r'^\d+[A-Z]?\.\s+.*?\.{3,}\s*\d+$', text):
        return True
        
    return False

def split_long_chunk(chunk, max_len=MAX_CHUNK_LEN, overlap=OVERLAP_LEN):
    """Splits a chunk that is too long into overlapping sub-chunks."""
    text = chunk["text"]
    meta = chunk["metadata"]
    
    if len(text) <= max_len:
        return [chunk]
        
    sub_chunks = []
    start = 0
    
    while start < len(text):
        end = start + max_len
        
        # Try to find a sentence boundary to cut cleanly
        if end < len(text):
            last_period = text.rfind('. ', start, end)
            last_newline = text.rfind('\n', start, end)
            cut_point = max(last_period, last_newline)
            
            if cut_point > start + (max_len // 2):
                end = cut_point + 1 # Include the period/newline
                
        sub_text = text[start:end].strip()
        
        if len(sub_text) > 50: # Only keep meaningful parts
            # Add "part" metadata so you know it's a continuation
            new_meta = {**meta}
            part_num = len(sub_chunks) + 1
            new_meta["part"] = part_num
            
            sub_chunks.append({
                "text": sub_text,
                "metadata": new_meta
            })
            
        start = end - overlap if end < len(text) else end
        
    return sub_chunks

def chunk_constitution(text, source):
    # (Unchanged, as it was working correctly)
    body_marker = "India, that is Bharat"
    marker_index = text.find(body_marker)
    start_pos = 0

    if marker_index != -1:
        line_start = text.rfind('\n', 0, marker_index)
        while line_start != -1:
            line_end = text.find('\n', line_start + 1)
            if line_end == -1:
                line_end = len(text)
            line = text[line_start:line_end].strip()
            if re.match(r'^1\.\s', line):
                start_pos = line_start
                break
            line_start = text.rfind('\n', 0, line_start)
    else:
        occurrences = [m.start() for m in re.finditer(r'THE CONSTITUTION OF INDIA', text)]
        if len(occurrences) >= 2:
            start_pos = occurrences[1]

    body_text = text[start_pos:]
    pattern = re.compile(r'^\s*(\d+[A-Z]*)\.\s+(?=[A-Z(])', re.MULTILINE)
    matches = list(pattern.finditer(body_text))

    chunks = []
    for i, match in enumerate(matches):
        article_num = match.group(1)
        start = match.start()
        end = matches[i+1].start() if i+1 < len(matches) else len(body_text)
        chunk_text = body_text[start:end].strip()
        chunks.append({
            "text": chunk_text,
            "metadata": {
                "source": source,
                "doc_type": "constitution",
                "article": article_num
            }
        })
    return chunks

def split_constitution_subsections(chunks):
    # (Unchanged)
    result = []
    for c in chunks:
        if c["metadata"].get("doc_type") != "constitution":
            result.append(c)
            continue

        article = c["metadata"].get("article", "")
        text = c["text"]

        heading_match = re.match(r'^\s*\d+[A-Z]*\.\s+', text)
        if not heading_match:
            result.append(c)
            continue

        search_start = heading_match.end()
        sub_match = re.search(r'(\d+)([A-Z])\.\s+(?=[A-Z(])', text[search_start:])

        if not sub_match:
            result.append(c)
            continue

        sub_abs_start = search_start + sub_match.start()
        parent_num = sub_match.group(1)
        sub_letter = sub_match.group(2)
        sub_article = f"{parent_num}{sub_letter}"

        if article != parent_num:
            result.append(c)
            continue

        parent_text = text[:sub_abs_start].strip()
        sub_text = text[sub_abs_start:].strip()

        if parent_text:
            result.append({"text": parent_text, "metadata": {**c["metadata"]}})
        if sub_text:
            result.append({"text": sub_text, "metadata": {**c["metadata"], "article": sub_article}})

    return result

def chunk_generic_act(text, source):
    pattern = re.compile(
        r'^\s*(?:\d{1,3}\[)?(?:(?:Section|Rule)\s+)?(\d+[A-Z]*)\.\s+',
        re.MULTILINE
    )
    matches = list(pattern.finditer(text))
    if not matches:
        pattern = re.compile(r'^\s*(\d+[A-Z]*)\.\s+', re.MULTILINE)
        matches = list(pattern.finditer(text))

    chunks = []
    prev_section_num = 0  # For the monotonic check
    
    for i, match in enumerate(matches):
        number_str = match.group(1)
        
        # FIX 1: Monotonic check (reject TOC entries and footnotes that go backwards)
        try:
            # Extract just the digits (e.g., "11A" -> 11)
            num_digits = int(re.match(r'(\d+)', number_str).group(1))
            if num_digits < prev_section_num - 5: 
                # Allow small backwards jumps for amendment inserts, but skip big jumps (like TOC)
                continue
            prev_section_num = num_digits
        except Exception:
            pass

        start = match.start()
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        chunk_text = text[start:end].strip()
        chunk_text = re.sub(r'^\d{1,3}\[\s*', '', chunk_text)
        
        # FIX 2: Min length check (kills "7. Certain legitimate uses" footnotes/TOC lines)
        if len(chunk_text) < MIN_CHUNK_LEN:
            continue
            
        chunks.append({
            "text": chunk_text,
            "metadata": {
                "source": source,
                "doc_type": "act",
                "section": number_str
            }
        })
    return chunks

def chunk_judgment(text, source):
    patterns = [
        re.compile(r'^\s*(\d+)\.\s+(?=[A-Z(])', re.MULTILINE),
        re.compile(r'^\s*Para\s+(\d+)\.\s+', re.MULTILINE | re.IGNORECASE),
        re.compile(r'^\s*(\d+)\s{2,}(?=[A-Z(])', re.MULTILINE),
    ]

    matches = []
    for pat in patterns:
        m = list(pat.finditer(text))
        if len(m) > len(matches):
            matches = m

    chunks = []
    if not matches:
        chunks.append({
            "text": text.strip(),
            "metadata": {"source": source, "doc_type": "judgment", "para": "unknown"}
        })
        return chunks

    for i, match in enumerate(matches):
        para_num = match.group(1)
        start = match.start()
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        chunk_text = text[start:end].strip()

        if len(chunk_text) < MIN_CHUNK_LEN:
            continue

        chunks.append({
            "text": chunk_text,
            "metadata": {"source": source, "doc_type": "judgment", "para": para_num}
        })
    return chunks

def main():
    input_file = PROJECT_ROOT / "data/processed/extracted_text.json"
    output_file = PROJECT_ROOT / "data/processed/chunks_v2.jsonl"

    with open(input_file, "r", encoding="utf-8") as f:
        extracted = json.load(f)

    all_chunks = []
    stats = {
        "total": 0, "toc_filtered": 0, "noise_filtered": 0, 
        "acts_processed": 0, "judgments_processed": 0,
        "long_chunks_split": 0
    }

    for filename, entry in extracted.items():
        if isinstance(entry, dict):
            text = entry.get("text", "")
            doc_type = entry.get("doc_type", "act")
        else:
            text = entry
            doc_type = "act"

        stats["total"] += 1

        if doc_type == "judgment":
            stats["judgments_processed"] += 1
            chunks = chunk_judgment(text, filename)
        else:
            stats["acts_processed"] += 1
            cleaned = clean_text(text)
            if "constitution" in filename.lower():
                chunks = chunk_constitution(cleaned, filename)
            else:
                chunks = chunk_generic_act(cleaned, filename)

        for c in chunks:
            if is_toc_chunk(c): 
                stats["toc_filtered"] += 1
                continue
            if is_noise_chunk(c): 
                stats["noise_filtered"] += 1
                continue
                
            # FIX 3: Split long chunks before saving
            if len(c["text"]) > MAX_CHUNK_LEN:
                split_chunks = split_long_chunk(c)
                all_chunks.extend(split_chunks)
                if len(split_chunks) > 1:
                    stats["long_chunks_split"] += 1
            else:
                all_chunks.append(c)

    before_count = len(all_chunks)
    all_chunks = split_constitution_subsections(all_chunks)
    after_count = len(all_chunks)
    split_extra = after_count - before_count

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print("="*40)
    print(f"Total docs scanned:      {stats['total']}")
    print(f"Acts processed:          {stats['acts_processed']}")
    print(f"Judgments processed:     {stats['judgments_processed']}")
    print(f"Filtered TOC:            {stats['toc_filtered']}")
    print(f"Filtered noise/short:    {stats['noise_filtered']}")
    print(f"Long sections split:     {stats['long_chunks_split']}")
    print(f"Sub-articles split out:  {split_extra}")
    print(f"Final chunks kept:       {len(all_chunks)} -> {output_file}")
    print("="*40)

if __name__ == "__main__":
    main()