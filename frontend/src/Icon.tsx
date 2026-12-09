export type IconName =
  | "new" | "settings" | "send" | "mic" | "stop" | "copy" | "sound" | "menu" | "close"
  | "spark" | "retry" | "trash" | "sidebar" | "panel-close" | "panel-open" | "search"
  | "more" | "chat" | "history" | "home" | "book" | "cpu" | "store" | "info" | "sun" | "moon";

export function Icon({ name, className = "" }: { name: IconName; className?: string }) {
  const paths: Record<IconName, string> = {
    new: "M12 5v14M5 12h14",
    settings: "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8Zm0-5v2m0 14v2m9-9h-2M5 12H3m15.36-6.36-1.42 1.42M7.05 16.95l-1.42 1.42m12.73 0-1.42-1.42M7.05 7.05 5.63 5.63",
    send: "M22 2 11 13M22 2l-7 20-4-9-9-4 20-7Z",
    mic: "M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Zm7 10a7 7 0 0 1-14 0m7 7v3m-4 0h8",
    stop: "M6 6h12v12H6z",
    copy: "M8 8h12v12H8zM4 16V4h12",
    sound: "M11 5 6 9H3v6h3l5 4V5Zm4 4a5 5 0 0 1 0 6m3-9a9 9 0 0 1 0 12",
    menu: "M4 6h16M4 12h16M4 18h16",
    close: "M18 6 6 18M6 6l12 12",
    spark: "m12 3 1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3Zm7 12 .9 2.1L22 18l-2.1.9L19 21l-.9-2.1L16 18l2.1-.9L19 15Z",
    retry: "M20 7v5h-5M4 17v-5h5M5.6 9A7 7 0 0 1 18 6l2 2M4 16l2 2a7 7 0 0 0 12.4-3",
    trash: "M3 6h18m-2 0-.9 14H5.9L5 6m4 0V4h6v2m-5 4v6m4-6v6",
    sidebar: "M4 5h16v14H4zM9 5v14m4-10 3 3-3 3",
    "panel-close": "M3 4h18v16H3zM9 4v16m8-11-3 3 3 3",
    "panel-open": "M3 4h18v16H3zM9 4v16m4-11 3 3-3 3",
    search: "m20 20-4.5-4.5M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0Z",
    more: "M5 12h.01M12 12h.01M19 12h.01",
    chat: "M21 11.5a8.5 8.5 0 0 1-12.2 7.6L3 21l1.9-5.1A8.5 8.5 0 1 1 21 11.5Z",
    history: "M3 12a9 9 0 1 0 2.6-6.4L3 8m0-5v5h5m4-1v5l3 2",
    home: "m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z",
    book: "M12 7v14m0-14C10.4 5.7 7.6 5 3.5 5v14c4.1 0 6.9.7 8.5 2m0-14c1.6-1.3 4.4-2 8.5-2v14c-4.1 0-6.9.7-8.5 2",
    cpu: "M9 9h6v6H9zM9 3v3m6-3v3m-6 12v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3M7 5h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2Z",
    store: "M3 10h18M5 10v11h14V10M4 10l2-7h12l2 7M9 21v-7h6v7M3 10a3 3 0 0 0 6 0 3 3 0 0 0 6 0 3 3 0 0 0 6 0",
    info: "M12 11v5m0-8h.01M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0Z",
    sun: "M12 3v2m0 14v2M5.64 5.64l1.42 1.42m9.88 9.88 1.42 1.42M3 12h2m14 0h2M5.64 18.36l1.42-1.42m9.88-9.88 1.42-1.42M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z",
    moon: "M20.9 13A9 9 0 0 1 11 3.1 9 9 0 1 0 20.9 13Z",
  };
  return <svg aria-hidden="true" viewBox="0 0 24 24" className={`icon ${className}`.trim()} fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d={paths[name]} /></svg>;
}
