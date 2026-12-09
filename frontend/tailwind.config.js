/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: { forest: '#174B35', leaf: '#63A84A', cream: '#F6F8F2', ink: '#18332A' },
      boxShadow: { soft: '0 12px 40px rgba(23,75,53,.09)' },
    },
  },
  plugins: [],
}
