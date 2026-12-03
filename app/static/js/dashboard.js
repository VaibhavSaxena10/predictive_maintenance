// Show a file picker only when the CSV or PDF input type is selected.
function updateInputs() {
    const extra = document.getElementById("extraInput");
    if (document.getElementById("csv").checked) {
        extra.innerHTML =
            `<label for="csv_file"><i class="fa-solid fa-file-csv form-icon"></i> Upload CSV</label>
             <input type="file" name="csv_file" id="csv_file" accept=".csv">`;
        extra.style.display = "block";
    } else if (document.getElementById("pdf").checked) {
        extra.innerHTML =
            `<label for="pdf_file"><i class="fa-solid fa-file-pdf form-icon"></i> Upload PDF</label>
             <input type="file" name="pdf_file" id="pdf_file" accept="application/pdf">`;
        extra.style.display = "block";
    } else {
        extra.innerHTML = "";
        extra.style.display = "none";
    }
}

for (const id of ["dataset", "random", "csv", "pdf"]) {
    document.getElementById(id).addEventListener("change", updateInputs);
}
window.onload = updateInputs;
