/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        court: {
          hard: "#2563eb",
          clay: "#b45309",
          grass: "#16a34a",
        },
      },
    },
  },
  plugins: [],
};
