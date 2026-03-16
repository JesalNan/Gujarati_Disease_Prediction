import tkinter as tk
from tkinter import messagebox, scrolledtext
from Final_Find_Symptoms import find_symptoms  # Assuming your main logic is in Final_Find_Symptoms.py


# GUI setup
def submit_input():
    input_text = symptom_input.get("1.0", "end-1c")  # Get the input text
    if input_text.strip() == "":
        messagebox.showwarning("Warning", "Please enter symptoms!")
        return

    try:
        result = find_symptoms(input_text)
        result_text.config(state=tk.NORMAL)
        result_text.delete("1.0", tk.END)  # Clear previous results
        result_text.insert(tk.INSERT, result)  # Insert the new result
        result_text.config(state=tk.DISABLED)  # Disable editing
    except Exception as e:
        messagebox.showerror("Error", f"An error occurred: {e}")


# Main window
root = tk.Tk()
root.title("Gujarati Disease Identification")
root.geometry("600x400")

# Input label and text box
input_label = tk.Label(root, text="Enter your symptoms (Gujarati):")
input_label.pack(pady=10)

symptom_input = tk.Text(root, height=5, width=60)
symptom_input.pack(pady=10)

# Submit button
submit_button = tk.Button(root, text="Submit", command=submit_input)
submit_button.pack(pady=10)

# Result label and text area
result_label = tk.Label(root, text="Predicted Diseases / Symptoms:")
result_label.pack(pady=10)

result_text = scrolledtext.ScrolledText(root, height=10, width=60, state=tk.DISABLED)
result_text.pack(pady=10)

# Start the GUI loop
root.mainloop()
