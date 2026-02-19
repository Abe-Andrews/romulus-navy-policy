import os
import sys
from docx2pdf import convert

def batch_convert_docx_to_pdf(folder_path):
    """
    Converts all .docx files in the specified folder to .pdf
    """
    # Check if the folder exists
    if not os.path.isdir(folder_path):
        print(f"Error: The directory '{folder_path}' does not exist.")
        return

    print(f"Starting conversion in: {folder_path}...")
    
    try:
        # docx2pdf automatically handles the loop and conversion for a directory
        convert(folder_path)
        print("\nSuccess! All .docx files have been converted to PDF.")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    # You can hardcode the path below or pass it as an argument
    # Example: target_directory = r"C:\Users\Name\Documents\Reports"
    
    if len(sys.argv) > 1:
        target_directory = sys.argv[1]
    else:
        target_directory = input("Enter the full path to the directory: ")

    batch_convert_docx_to_pdf("/Users/abrahamandrews/Desktop/PDF Conversion Zone")