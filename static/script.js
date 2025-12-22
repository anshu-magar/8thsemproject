// Signify - AI Hand Gestures Recognition
// JavaScript for animations and interactivity

document.addEventListener("DOMContentLoaded", function () {
  // Initialize scroll animations
  initScrollAnimations();

  // Initialize smooth scrolling for anchor links
  initSmoothScroll();

  // Initialize header scroll effect
  initHeaderScroll();

  // Initialize project dialog interactions
  initProjectDialog();
});

// Scroll Animations
function initScrollAnimations() {
  const animatedElements = document.querySelectorAll(".features, .step, .cta");

  const observerOptions = {
    root: null,
    rootMargin: "0px",
    threshold: 0.15,
  };

  const observer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("animate");
        // Optional: unobserve after animation
        // observer.unobserve(entry.target);
      }
    });
  }, observerOptions);

  animatedElements.forEach((element) => {
    observer.observe(element);
  });
}

// Smooth Scrolling for anchor links
function initSmoothScroll() {
  const links = document.querySelectorAll('a[href^="#"]');

  links.forEach((link) => {
    link.addEventListener("click", function (e) {
      const href = this.getAttribute("href");

      if (href === "#") return;

      e.preventDefault();

      const target = document.querySelector(href);

      if (target) {
        const headerHeight = document.querySelector(".header").offsetHeight;
        const targetPosition =
          target.getBoundingClientRect().top +
          window.pageYOffset -
          headerHeight;

        window.scrollTo({
          top: targetPosition,
          behavior: "smooth",
        });
      }
    });
  });
}

// Header scroll effect
function initHeaderScroll() {
  const header = document.querySelector(".header");
  let lastScrollY = window.scrollY;

  window.addEventListener("scroll", () => {
    const currentScrollY = window.scrollY;

    if (currentScrollY > 100) {
      header.style.boxShadow = "0 2px 20px rgba(0, 0, 0, 0.1)";
    } else {
      header.style.boxShadow = "none";
    }

    lastScrollY = currentScrollY;
  });
}

// Project dialog interactions
function initProjectDialog() {
  const dialog = document.getElementById("projectDialog");
  if (!dialog) return;

  const openers = document.querySelectorAll(".open-dialog");
  const closeBtn = dialog.querySelector(".dialog-close");
  const overlay = dialog.querySelector(".dialog-overlay");

  const openDialog = (event) => {
    if (event) event.preventDefault();
    dialog.classList.add("visible");
    dialog.setAttribute("aria-hidden", "false");
    document.body.classList.add("dialog-open");
  };

  const closeDialog = () => {
    dialog.classList.remove("visible");
    dialog.setAttribute("aria-hidden", "true");
    document.body.classList.remove("dialog-open");
  };

  openers.forEach((opener) => {
    opener.addEventListener("click", openDialog);
  });

  if (closeBtn) {
    closeBtn.addEventListener("click", closeDialog);
  }

  if (overlay) {
    overlay.addEventListener("click", closeDialog);
  }

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && dialog.classList.contains("visible")) {
      closeDialog();
    }
  });
}

// Optional: Add hand wave animation on hover for CTA section
const ctaHands = document.querySelectorAll(".cta-hands .hand");
ctaHands.forEach((hand) => {
  hand.addEventListener("mouseenter", function () {
    this.style.animation = "wave 0.5s ease-in-out";
  });

  hand.addEventListener("animationend", function () {
    this.style.animation = "float 3s ease-in-out infinite";
  });
});

// Add wave animation keyframes dynamically
const styleSheet = document.createElement("style");
styleSheet.textContent = `
    @keyframes wave {
        0%, 100% { transform: rotate(0deg); }
        25% { transform: rotate(20deg); }
        75% { transform: rotate(-20deg); }
    }
`;
document.head.appendChild(styleSheet);
