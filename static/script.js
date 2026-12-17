
const form = document.getElementById("form");
const fileInput = document.getElementById("audio");
const fileTitle = document.getElementById("file-title");
const fileSub = document.getElementById("file-sub");
const message = document.getElementById("message");
const result = document.getElementById("result");
const button = document.getElementById("analyze");
const urlInput = document.querySelector(".url[name='audio_url']");

fileInput.addEventListener("change", () => {
    if (fileInput.files.length) {
        fileTitle.textContent = fileInput.files[0].name;
        fileSub.textContent = "Ready to analyze";
        urlInput.value = "";
    }
});

urlInput.addEventListener("input", () => {
    if (urlInput.value.trim()) {
        fileInput.value = "";
        fileTitle.textContent = "Drop your audio here";
        fileSub.textContent = "or browse files · MP3, WAV, FLAC, M4A";
    }
});

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    message.textContent = "";
    result.hidden = true;

    if (!fileInput.files.length && !urlInput.value.trim()) {
        message.textContent =
            "Please choose a song or paste a direct audio link.";
        return;
    }

    button.disabled = true;
    button.textContent = "ANALYZING...";

    try {
        const data = new FormData(form);

        const response = await fetch("/analyze", {
            method: "POST",
            body: data
        });

        const json = await response.json();

        if (!response.ok) {
            throw new Error(json.error || "Something went wrong.");
        }

        const prediction = json.result;

        document.getElementById("mood").textContent =
            prediction.mood || "Not available";

        document.getElementById("category-result").textContent =
    prediction.genre
        ? `${prediction.genre} (${prediction.genre_confidence}% confidence)`
        : "Not available";

        document.getElementById("valence").textContent =
            prediction.valence + " / 9";

        document.getElementById("arousal").textContent =
            prediction.arousal + " / 9";

        document.getElementById("detail").textContent =
            "Your song has been analyzed successfully.";

        result.hidden = false;

    } catch (error) {
        message.textContent = error.message;

    } finally {
        button.disabled = false;
        button.innerHTML = 'ANALYZE MY MUSIC <span>↗</span>';
    }
});
