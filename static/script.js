const form = document.querySelector("form");

const button = document.querySelector("button");

form.addEventListener("submit", () => {

    button.innerText = "CHECKING...";

    button.style.background = "#999";

});
