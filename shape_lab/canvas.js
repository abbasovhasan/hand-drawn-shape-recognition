export default function ({ parentElement, data, setStateValue }) {
  const canvas = parentElement.querySelector("canvas");
  const clear = parentElement.querySelector("button");
  const context = canvas.getContext("2d", { alpha: false });
  const listeners = new AbortController();
  const { signal } = listeners;
  let pointer = null;
  let last = null;

  const blank = () => {
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, canvas.width, canvas.height);
  };
  if (!canvas.dataset.ready) {
    blank();
    canvas.dataset.ready = "true";
    if (data?.png?.startsWith("data:image/png;base64,")) {
      const saved = new Image();
      saved.onload = () => {
        if (!signal.aborted && canvas.dataset.edited !== "true") context.drawImage(saved, 0, 0);
      };
      saved.src = data.png;
    }
  }
  context.strokeStyle = "#152744";
  context.fillStyle = "#152744";
  context.lineWidth = 6;
  context.lineCap = "round";
  context.lineJoin = "round";

  const coords = (event) => {
    const box = canvas.getBoundingClientRect();
    return [
      (event.clientX - box.left) * canvas.width / box.width,
      (event.clientY - box.top) * canvas.height / box.height,
    ];
  };
  const extend = (event) => {
    const next = coords(event);
    context.beginPath();
    context.moveTo(...last);
    context.lineTo(...next);
    context.stroke();
    last = next;
  };
  canvas.addEventListener("pointerdown", (event) => {
    if (pointer !== null || (event.pointerType === "mouse" && event.button !== 0)) return;
    pointer = event.pointerId;
    canvas.dataset.edited = "true";
    canvas.setPointerCapture(pointer);
    last = coords(event);
    context.fillStyle = "#152744";
    context.beginPath();
    context.arc(...last, 3, 0, 2 * Math.PI);
    context.fill();
  }, { signal });
  canvas.addEventListener("pointermove", (event) => {
    if (event.pointerId === pointer) extend(event);
  }, { signal });
  for (const eventName of ["pointerup", "pointercancel", "lostpointercapture"]) {
    canvas.addEventListener(eventName, (event) => {
      if (event.pointerId !== pointer) return;
      if (eventName === "pointerup") extend(event);
      pointer = null;
      last = null;
      setStateValue("png", canvas.toDataURL("image/png"));
    }, { signal });
  }
  clear.addEventListener("click", () => {
    canvas.dataset.edited = "true";
    pointer = null;
    last = null;
    blank();
    setStateValue("png", "");
  }, { signal });
  return () => listeners.abort();
}
