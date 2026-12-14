import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import { BrowserRouter } from 'react-router-dom';
import { ThemeProvider } from '@mui/material/styles';
import CssBaseline from '@mui/material/CssBaseline';
import App from './App.tsx'
import theme from './theme.ts';
import { i18nReady } from './i18n';

// Render once the remembered (or browser) language is loaded, so a non-English
// visitor never sees the English text flash first. English needs no fetch.
void i18nReady.finally(() => {
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <BrowserRouter>
      <ThemeProvider theme={theme}>
        <CssBaseline />
        <App />
      </ThemeProvider>
      </BrowserRouter>
    </StrictMode>,
  )
})
