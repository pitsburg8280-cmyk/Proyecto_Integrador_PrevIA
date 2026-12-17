"""Prueba de humo de la app Streamlit usando el framework oficial AppTest.

Recorre todas las páginas y pulsa el botón del predictor para detectar
excepciones de runtime. No sustituye la revisión manual de la UI, pero valida
que el script se ejecuta sin errores en cada sección.

Ejecución:
    python test_app.py
"""
import sys

from streamlit.testing.v1 import AppTest


def main() -> int:
    # Evita UnicodeEncodeError al imprimir emojis en consolas cp1252.
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass

    at = AppTest.from_file("app.py", default_timeout=180)
    at.run()

    def nav_radio():
        """Localiza el radio de navegación (el del menú lateral)."""
        for r in at.radio:
            if any("Resumen ejecutivo" in str(o) for o in r.options):
                return r
        return None

    failed = 0
    nav = nav_radio()
    pages = list(nav.options)
    print(f"Paginas: {len(pages)}")

    for page in pages:
        nav_radio().set_value(page).run()
        errs = [str(e.value) for e in at.exception]
        ok = not errs
        if not ok:
            failed += 1
        print(f"  [{('OK' if ok else 'ERROR')}] {page}")
        if errs:
            print("        ", errs[0][:200])

    # Prueba el botón de predicción en la página del predictor.
    nav_radio().set_value([p for p in pages if "Predictor" in p][0]).run()
    if at.button:
        at.button[0].click().run()
        errs = [str(e.value) for e in at.exception]
        ok = not errs
        if not ok:
            failed += 1
        print(f"  [{'OK' if ok else 'ERROR'}] Click en 'Predecir riesgo'")
        if errs:
            print("        ", errs[0][:200])
        print(f"  Metricas renderizadas en predictor: {len(at.metric)}")

    print()
    print("RESULTADO:", "TODO OK" if failed == 0 else f"{failed} fallo(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
