(() => {
  "use strict";

  document.querySelectorAll("iframe[data-guess-number-game]").forEach((frame) => {
    let observer;
    let pending;

    const connect = () => {
      observer?.disconnect();
      cancelAnimationFrame(pending);
      try {
        const content = frame.contentDocument;
        if (!content?.body) return;
        const resize = () => {
          cancelAnimationFrame(pending);
          pending = requestAnimationFrame(() => {
            const height = Math.ceil(Math.max(
              content.body.scrollHeight,
              content.body.getBoundingClientRect().height,
            ));
            if (height > 0) frame.style.height = `${height + 2}px`;
          });
        };
        if ("ResizeObserver" in window) {
          observer = new ResizeObserver(resize);
          observer.observe(content.body);
        }
        content.fonts?.ready.then(resize);
        resize();
      } catch {
        // Keep the native frame and its independent-page link usable.
      }
    };

    frame.addEventListener("load", connect);
    if (frame.contentDocument?.readyState === "complete") connect();
  });
})();
