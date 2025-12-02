import os

def parse_form_file(form_file_path):
    """Parses the form.txt file and returns a mapping of file_id to author_id."""
    file_author_map = {}
    with open(form_file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) > 1:
                file_id, author_id = parts[0], parts[1]
                file_author_map[file_id] = author_id
    return file_author_map

def parse_word_file(word_file_path):
    """Parses the word.txt file and returns a mapping of file_id to annotations."""
    word_annotations = {}
    with open(word_file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 9:
                file_id, annotation = parts[0], parts[-1]
                word_annotations[file_id] = annotation
    return word_annotations

def process_split_file(split_file_path, word_annotations, file_author_map, output_file_path):
    """Processes a split file (train, val, or test) and generates the corresponding output file."""
    with open(split_file_path, 'r') as split_file, open(output_file_path, 'w') as output_file:
        for line in split_file:
            file_id = line.strip().split(',')[0]
            base_file_id = '-'.join(file_id.split('-')[:2])
            author_id = file_author_map.get(base_file_id, "unknown")
            annotation = word_annotations.get(file_id, "unknown")
            output_file.write(f"{file_id} {author_id} {annotation}\n")

def main():
    # Define file paths
    directory = "."
    form_file_path = os.path.join(directory, "forms.txt")
    word_file_path = os.path.join(directory, "words.txt")
    train_file_path = os.path.join(directory, "train.txt")
    val_file_path = os.path.join(directory, "val.txt")
    test_file_path = os.path.join(directory, "test.txt")

    output_train_path = os.path.join(directory, "iam_words_train.txt")
    output_val_path = os.path.join(directory, "iam_words_val.txt")
    output_test_path = os.path.join(directory, "iam_words_test.txt")

    # Parse the form and word files
    file_author_map = parse_form_file(form_file_path)
    word_annotations = parse_word_file(word_file_path)

    # Process each split file
    process_split_file(train_file_path, word_annotations, file_author_map, output_train_path)
    process_split_file(val_file_path, word_annotations, file_author_map, output_val_path)
    process_split_file(test_file_path, word_annotations, file_author_map, output_test_path)

if __name__ == "__main__":
    main()
