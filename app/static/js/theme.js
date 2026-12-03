// Dark/light theme toggle shared by every page.
function toggleTheme() {
    document.body.classList.toggle("light-mode");
    const label = document.getElementById("theme-label");
    label.textContent = document.body.classList.contains("light-mode")
        ? "Light Mode ☀️"
        : "Dark Mode 🌙";
}
