import os

# Define the target folder path
target_folder = r"C:\Users\120377421\Claude\Projects\Summer camps\Camp 2 - LEGO Serious Play (UPDATED)\Team_Code_Launchpad"

# Define the output summary text file name
output_filename = "directory_contents_summary.txt"
output_filepath = os.path.join(target_folder, output_filename)

def export_directory_contents(folder_path, output_path):
    # Verify if the target path exists
    if not os.path.exists(folder_path):
        print(f"Error: The directory '{folder_path}' does not exist.")
        return

    try:
        with open(output_path, "w", encoding="utf-8") as out_file:
            # os.walk travels through the entire folder tree
            for root, dirs, files in os.walk(folder_path):
                # Format and write current directory header
                out_file.write(f"\n{'='*80}\n")
                out_file.write(f"DIRECTORY: {root}\n")
                out_file.write(f"{'='*80}\n\n")

                # List subdirectories present in the current root
                if dirs:
                    out_file.write("Subdirectories:\n")
                    for d in dirs:
                        out_file.write(f"  - {os.path.join(root, d)}\n")
                    out_file.write("\n")

                # List and read each file
                for file in files:
                    file_path = os.path.join(root, file)

                    # Skip the newly created output file to avoid reading its own output
                    if file_path == output_path:
                        continue

                    out_file.write(f"FILE PATH: {file_path}\n")
                    out_file.write(f"{'-'*40}\n")

                    # Attempt to read and write the contents of the file
                    try:
                        # 'errors="replace"' handles decoding issues gracefully for mixed formatting
                        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                            contents = f.read()
                            out_file.write(contents)
                    except Exception as e:
                        # Captures permission errors, binary files, etc.
                        out_file.write(f"[Unable to read content. Reason: {e}]\n")
                    
                    out_file.write(f"\n{'-'*40}\n\n")

        print(f"The summary has been successfully generated at:\n{output_path}")

    except Exception as e:
        print(f"An error occurred while creating the summary file: {e}")

if __name__ == "__main__":
    export_directory_contents(target_folder, output_filepath)