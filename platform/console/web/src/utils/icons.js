/** Single source of truth for console route icons (shared by App shell and Overview hub). */
export const ROUTE_ICON_PATHS = {
  overview: "M3 13h8V3H3v10zm0 8h8v-6H3v6zm10 0h8V11h-8v10zm0-18v6h8V3h-8z",
  gpu: "M4 6h16v12H4V6zm3 3v6h10V9H7zm2 2h2v2H9v-2zm4 0h2v2h-2v-2z",
  infer: "M3 17l6-6 4 4 8-8v5h2V3h-9v2h5l-6 6-4-4-7 7 1 3z",
  tokens: "M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zm0 3a7 7 0 1 1 0 14 7 7 0 0 1 0-14zm-1 4h2v2h2v2h-2v2h-2v-2H9v-2h2V9z",
  test: "M9 3h6v2l-1 1v4.2l4.8 8.3A1.5 1.5 0 0 1 17.5 21h-11a1.5 1.5 0 0 1-1.3-2.5L10 10.2V6L9 5V3zm1.5 2v5.6L7.1 16h9.8l-3.4-5.4V5h-3z",
  services: "M4 6h16v4H4V6zm0 8h16v4H4v-4zm2 1.5v1h2v-1H6zm0-8v1h2v-1H6z",
  governance: "M12 2L4 5v6.09c0 5.05 3.41 9.76 8 10.91 4.59-1.15 8-5.86 8-10.91V5l-8-3z",
  logs: "M4 5h16v2H4V5zm0 4h16v2H4V9zm0 4h12v2H4v-2zm0 4h9v2H4v-2z",
  omni: "M12 3l1.9 5.6L19.5 10.5l-5.6 1.9L12 18l-1.9-5.6-5.6-1.9 5.6-1.9L12 3z",
};

export function routeIconPath(id) {
  return ROUTE_ICON_PATHS[id] || ROUTE_ICON_PATHS.overview;
}
