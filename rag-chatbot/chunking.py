def split_text(text, chunk_size=200, overlap=50):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


def recursive_split(text, chunk_size=200, overlap=50, separators=None):

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    if not text or not text.strip():
        return []

    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    # Step 1: Recursively split text into smaller pieces
    def split_text(text, separators):

        if len(text) <= chunk_size:
            return [text]

        if not separators:
            return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

        separator = separators[0]

        if separator == "":
            return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

        parts = text.split(separator)

        # Preserve separators
        parts = [
            part + separator if i < len(parts) - 1 else part
            for i, part in enumerate(parts)
        ]

        chunks = []
        current_chunk = ""

        for part in parts:
            if not part:
                continue

            if len(part) > chunk_size:
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""

                chunks.extend(split_text(part, separators[1:]))

            elif len(current_chunk) + len(part) <= chunk_size:
                current_chunk += part

            else:
                if current_chunk:
                    chunks.append(current_chunk)

                current_chunk = part

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    # Step 2: Generate semantic chunks
    chunks = split_text(text, separators)

    # Step 3: Apply overlap without exceeding chunk_size
    overlapped_chunks = []
    current_chunk = ""

    for chunk in chunks:
        if len(current_chunk) + len(chunk) <= chunk_size:
            current_chunk += chunk

        else:
            if current_chunk:
                overlapped_chunks.append(current_chunk)

            available_overlap = min(overlap, chunk_size - len(chunk))

            overlap_text = (
                current_chunk[-available_overlap:] if available_overlap else ""
            )

            current_chunk = overlap_text + chunk

    if current_chunk:
        overlapped_chunks.append(current_chunk)

    return overlapped_chunks


# Example usage
if __name__ == "__main__":
    with open("knowledge.txt", "r", encoding="utf-8") as file:
        text = file.read()

    chunks = recursive_split(text, chunk_size=200, overlap=50)

    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i + 1} ({len(chunk)} characters):")
        print(chunk)
