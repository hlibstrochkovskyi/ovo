const CHEVRON = `<svg class="ui-chev" width="10" height="10" viewBox="0 0 10 10" fill="none" aria-hidden="true"><path d="M2.5 3.75 5 6.25 7.5 3.75" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const CHECK = `<svg class="ui-check" width="11" height="11" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M2.5 6.2 4.8 8.5 9.5 3.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

let activeClose: (() => void) | null = null;

function enhanceOne(sel: HTMLSelectElement) {
  if (sel.dataset.uiSelect) return;
  sel.dataset.uiSelect = "1";

  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.className = "ui-select";
  trigger.setAttribute("aria-haspopup", "listbox");
  trigger.setAttribute("aria-expanded", "false");
  if (sel.title) trigger.title = sel.title;
  const label = document.createElement("span");
  label.className = "ui-select-label";
  trigger.append(label);
  trigger.insertAdjacentHTML("beforeend", CHEVRON);

  sel.classList.add("ui-select-native");
  sel.tabIndex = -1;
  sel.after(trigger);

  const sync = () => {
    const opt = sel.selectedOptions[0] ?? sel.options[0];
    label.textContent = opt ? opt.textContent : "";
    trigger.hidden = sel.hidden;
    trigger.disabled = sel.disabled;
    trigger.setAttribute("aria-label", sel.getAttribute("aria-label") ?? sel.title ?? "");
  };

  const proto = HTMLSelectElement.prototype;
  const valDesc = Object.getOwnPropertyDescriptor(proto, "value")!;
  Object.defineProperty(sel, "value", {
    configurable: true,
    get() {
      return valDesc.get!.call(this);
    },
    set(v: string) {
      valDesc.set!.call(this, v);
      sync();
    },
  });
  const idxDesc = Object.getOwnPropertyDescriptor(proto, "selectedIndex")!;
  Object.defineProperty(sel, "selectedIndex", {
    configurable: true,
    get() {
      return idxDesc.get!.call(this);
    },
    set(v: number) {
      idxDesc.set!.call(this, v);
      sync();
    },
  });

  sel.addEventListener("change", sync);
  new MutationObserver(sync).observe(sel, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ["hidden", "disabled", "title", "aria-label"],
  });
  sync();

  const openMenu = () => {
    if (activeClose) {
      const wasOpen = trigger.getAttribute("aria-expanded") === "true";
      activeClose();
      if (wasOpen) return;
    }
    if (!sel.options.length) return;

    const menu = document.createElement("div");
    menu.className = "ui-menu";
    menu.setAttribute("role", "listbox");
    const items: HTMLButtonElement[] = [];

    for (const opt of Array.from(sel.options)) {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "ui-menu-item";
      item.setAttribute("role", "option");
      const selected = opt.value === sel.value;
      item.setAttribute("aria-selected", String(selected));
      if (selected) item.classList.add("selected");
      item.disabled = opt.disabled;
      const text = document.createElement("span");
      text.textContent = opt.textContent ?? "";
      item.append(text);
      if (selected) item.insertAdjacentHTML("beforeend", CHECK);
      item.onclick = () => {
        const changed = sel.value !== opt.value;
        sel.value = opt.value;
        close();
        if (changed) sel.dispatchEvent(new Event("change", { bubbles: true }));
        trigger.focus();
      };
      items.push(item);
      menu.append(item);
    }

    const host = sel.closest("dialog") ?? document.body;
    host.append(menu);
    trigger.setAttribute("aria-expanded", "true");
    trigger.classList.add("open");

    const rect = trigger.getBoundingClientRect();
    const minW = Math.max(rect.width, 96);
    menu.style.minWidth = `${minW}px`;
    const mRect = menu.getBoundingClientRect();
    const spaceBelow = window.innerHeight - rect.bottom - 8;
    const top = spaceBelow >= mRect.height || spaceBelow >= rect.top
      ? Math.min(rect.bottom + 4, window.innerHeight - mRect.height - 8)
      : Math.max(8, rect.top - mRect.height - 4);
    const left = Math.max(8, Math.min(rect.left, window.innerWidth - mRect.width - 8));
    menu.style.top = `${top}px`;
    menu.style.left = `${left}px`;

    let focused = Math.max(0, items.findIndex((i) => i.classList.contains("selected")));

    const onDown = (e: MouseEvent) => {
      if (!menu.contains(e.target as Node) && !trigger.contains(e.target as Node)) close();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        close();
        trigger.focus();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        focused = (focused + 1) % items.length;
        items[focused]?.focus();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        focused = (focused - 1 + items.length) % items.length;
        items[focused]?.focus();
      }
    };
    const onScroll = (e: Event) => {
      if (e.target !== menu) close();
    };

    const close = () => {
      menu.remove();
      trigger.setAttribute("aria-expanded", "false");
      trigger.classList.remove("open");
      window.removeEventListener("mousedown", onDown, true);
      window.removeEventListener("keydown", onKey, true);
      window.removeEventListener("resize", close);
      window.removeEventListener("scroll", onScroll, true);
      if (activeClose === close) activeClose = null;
    };

    activeClose = close;
    window.addEventListener("mousedown", onDown, true);
    window.addEventListener("keydown", onKey, true);
    window.addEventListener("resize", close);
    window.addEventListener("scroll", onScroll, true);
  };

  trigger.onclick = openMenu;
  trigger.onkeydown = (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp" || e.key === " " || e.key === "Enter") {
      e.preventDefault();
      openMenu();
    }
  };
}

export function initCustomSelects() {
  const scan = (root: ParentNode) => {
    for (const sel of root.querySelectorAll("select")) {
      enhanceOne(sel);
    }
  };
  scan(document.body);
  new MutationObserver((records) => {
    for (const r of records) {
      for (const node of r.addedNodes) {
        if (node instanceof HTMLSelectElement) enhanceOne(node);
        else if (node instanceof Element) scan(node);
      }
    }
  }).observe(document.body, { childList: true, subtree: true });
}
