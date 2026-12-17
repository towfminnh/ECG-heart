export let language = localStorage.getItem("tdm-language") === "en" ? "en" : "vi";
export const translate = (vi, en) => language === "vi" ? vi : en;

const toggle = document.querySelector("#language");
const text = [...document.querySelectorAll("[data-en]")].map(node => [node, node.textContent]);
const labels = [...document.querySelectorAll("[data-en-label]")].map(node => [node, node.getAttribute("aria-label")]);

function applyLanguage() {
  document.documentElement.lang = language;
  toggle.textContent = translate("EN", "VI");
  toggle.setAttribute("aria-label", translate("Switch to English", "Chuyển sang tiếng Việt"));
  for (const [node, vi] of text) node.textContent = translate(vi, node.dataset.en);
  for (const [node, vi] of labels) node.setAttribute("aria-label", translate(vi, node.dataset.enLabel));
  document.dispatchEvent(new Event("tdm-language-change"));
}

toggle.addEventListener("click", () => {
  language = translate("en", "vi");
  localStorage.setItem("tdm-language", language);
  applyLanguage();
});
applyLanguage();
