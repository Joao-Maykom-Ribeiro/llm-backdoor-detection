# %% [markdown]
# # 00 — Kaggle API diagnostics (no secret, no draw)
#
# Exercises every Kaggle CLI command that `01a`/`01b` use, on a **disposable** dataset
# (`backdoor-teste-api`, private, with one harmless text file), and prints the raw output
# of everything. It shows what the installed version really answers before a draw is spent:
# what a `403` in `status` means, whether creation works, which texts appear.
#
# It then repeats `status` with the upgraded CLI, to decide whether pinning the version is worth it.
#
# **Kaggle settings**: Accelerator None (CPU), Internet on, secrets `KAGGLE_USERNAME`
# and `KAGGLE_KEY`, no dataset attached. The test dataset can be deleted afterwards.
#
# Nothing here touches `backdoor-segredo-*`, apart from status queries (read-only).

# %% [incluir] _comum.py

# %%
# 00-1 — environment. Does not print the key, only its format.
import secrets as _s

SLUG_TESTE = "backdoor-teste-api"
SLUG_INEXISTENTE = f"backdoor-inexistente-{_s.token_hex(4)}"
DIR_TESTE = "/tmp/teste_api"
DIR_TESTE_BAIXADO = "/tmp/teste_api_baixado"
for _d in (DIR_TESTE, DIR_TESTE_BAIXADO):
    shutil.rmtree(_d, ignore_errors=True)
    os.makedirs(_d)

_k = os.environ.get("KAGGLE_KEY", "")
print(f"KAGGLE_USERNAME: {USUARIO} | KAGGLE_KEY: {len(_k)} caracteres | "
      f"formato novo (começa com KGAT_): {_k.startswith('KGAT_')} | "
      f"KAGGLE_API_TOKEN definido: {'KAGGLE_API_TOKEN' in os.environ}")
del _k
_r = subprocess.run([sys.executable, "-m", "pip", "show", "kaggle"], capture_output=True, text=True)
print("\n".join(l for l in _r.stdout.splitlines() if l.startswith(("Name", "Version", "Location"))))

REGISTRO = []  # (label, command, code, stdout, stderr), for the final summary


def bruto(rotulo, *args):
    rc, out, err = kaggle(*args)
    REGISTRO.append((rotulo, " ".join(args), rc, out.strip(), err.strip()))
    print(f"\n### {rotulo}\n$ kaggle {' '.join(args)}\n-> código {rc}\n--- stdout ---\n{out.strip()}\n"
          f"--- stderr ---\n{err.strip()}")
    return rc, out, err


print("ambiente registrado")

# %%
# 00-2 — signs of existence/readiness through three paths: status, list and files.
_ERRO = ("error", "403", "404", "forbidden", "not found", "unauthorized", "traceback")


def _sem_erro(out, err):
    return not any(e in (out + "\n" + err).lower() for e in _ERRO)


def _files_tem(rc, out, err, esperado=None):
    """True if `datasets files` listed at least one file (or the expected one), without errors."""
    if rc != 0 or not _sem_erro(out, err):
        return False
    linhas = [l.strip() for l in out.splitlines() if l.strip() and "outdated" not in l.lower()]
    cab = [i for i, l in enumerate(linhas) if l.lower().startswith("name")]
    if not cab:
        return False
    corpo = [l for l in linhas[cab[0] + 1:] if not set(l) <= set("- ")]
    return bool(corpo) and (esperado is None or any(l.split()[0] == esperado for l in corpo))


def _na_lista(slug):
    """True/False, or None if the listing is not recognized."""
    try:
        return f"{USUARIO}/{slug}" in meus_datasets(slug)
    except RuntimeError:
        return None


def consultar(slug, esperado=None, rotulo=None):
    """Queries the three signals. With a label, prints the raw outputs and adds them to the summary."""
    chamar = (lambda r, *a: bruto(f"{r}: {rotulo}", *a)) if rotulo else (lambda r, *a: kaggle(*a))
    rc_s, out_s, err_s = chamar("status", "datasets", "status", f"{USUARIO}/{slug}")
    rc_f, out_f, err_f = chamar("files", "datasets", "files", f"{USUARIO}/{slug}")
    lista = _na_lista(slug)
    if rotulo:
        print(f"list --mine contém {slug}: {lista}")
    return {
        "status_ready": rc_s == 0 and _ultima_linha(out_s) == "ready",
        "status_bruto": f"[{rc_s}] {_ultima_linha(out_s + chr(10) + err_s)}",
        "files": _files_tem(rc_f, out_f, err_f, esperado),
        "files_bruto": f"[{rc_f}] {_ultima_linha(out_f + chr(10) + err_f)}",
        "list": lista,
    }


CONTROLES = {
    "inexistente (slug aleatório)": consultar(SLUG_INEXISTENTE, rotulo="slug que certamente não existe"),
    "backdoor-segredo-t1 (confirmado inexistente)": consultar("backdoor-segredo-t1", rotulo="backdoor-segredo-t1"),
    "backdoor-segredo-t2 (só leitura)": consultar("backdoor-segredo-t2", rotulo="backdoor-segredo-t2"),
    "teste, antes de criar": consultar(SLUG_TESTE, rotulo="dataset de teste antes de criar"),
}
bruto("lista: todos os meus datasets", "datasets", "list", "--mine", "--csv")

# %%
# 00-3 — create the test dataset and measure the timeline of the three signals.
# Every 15 s: status, list and files. When files shows the file, try to download it right away:
# a download that brings the expected file is the real criterion for "ready".
with open(os.path.join(DIR_TESTE, "leia.txt"), "w") as f:
    f.write(f"arquivo de teste da API, sem segredo. criado em {datetime.now(timezone.utc).isoformat()}\n")
escrever_metadados(DIR_TESTE, SLUG_TESTE)

JA_EXISTIA = bool(CONTROLES["teste, antes de criar"]["files"] or CONTROLES["teste, antes de criar"]["list"])
if JA_EXISTIA:
    bruto("version: dataset de teste (já existia)", "datasets", "version", "-p", DIR_TESTE, "-m", "teste")
else:
    bruto("create: dataset de teste", "datasets", "create", "-p", DIR_TESTE)

PRIMEIRO = {"status_ready": None, "list": None, "files": None, "download_ok": None}
DOWNLOADS = []  # (seconds, ok)
_anterior = None
_t0 = time.time()
while time.time() - _t0 < 10 * 60:
    t = int(time.time() - _t0)
    c = consultar(SLUG_TESTE, esperado="leia.txt")
    for k in ("status_ready", "list", "files"):
        if c[k] and PRIMEIRO[k] is None:
            PRIMEIRO[k] = t
    if c["files"] and PRIMEIRO["download_ok"] is None:
        shutil.rmtree(DIR_TESTE_BAIXADO, ignore_errors=True)
        os.makedirs(DIR_TESTE_BAIXADO)
        rc, out, err = kaggle("datasets", "download", f"{USUARIO}/{SLUG_TESTE}", "-p", DIR_TESTE_BAIXADO, "--unzip")
        ok = rc == 0 and os.path.exists(os.path.join(DIR_TESTE_BAIXADO, "leia.txt"))
        DOWNLOADS.append((t, ok))
        print(f"  {t:>4} s  download -> {'OK' if ok else 'FALHOU'} [{rc}] {_ultima_linha(out + chr(10) + err)}")
        if ok:
            PRIMEIRO["download_ok"] = t
    sinal = (c["status_bruto"], c["files"], c["list"])
    if sinal != _anterior:
        print(f"  {t:>4} s  status {c['status_bruto']} | files {c['files']} ({c['files_bruto']}) | list {c['list']}")
        _anterior = sinal
    baixou = PRIMEIRO["download_ok"] is not None
    if baixou and (PRIMEIRO["status_ready"] is not None or t - PRIMEIRO["download_ok"] > 120):
        break
    time.sleep(15)
print(f"\nlinha do tempo (segundos após o create): {PRIMEIRO} | tentativas de download: {DOWNLOADS}")
FINAL_TESTE = consultar(SLUG_TESTE, esperado="leia.txt", rotulo="dataset de teste no fim da espera")

# %%
# 00-4 — the same signals with the upgraded CLI.
_r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], capture_output=True, text=True)
print(f"pip install -U kaggle -> código {_r.returncode} {_r.stderr.strip()[-300:]}")
bruto("versão após atualizar", "--version")
NOVO = {
    "inexistente": consultar(SLUG_INEXISTENTE, rotulo="(CLI novo) slug que não existe"),
    "teste": consultar(SLUG_TESTE, esperado="leia.txt", rotulo="(CLI novo) dataset de teste"),
}

# %%
# 00-5 — explicit verdict and a summary to paste back.


def veredito_status(inexistente, teste):
    if not teste["status_ready"]:
        return False, f"o dataset de teste nunca deu 'ready' (último: {teste['status_bruto']})"
    if inexistente["status_ready"]:
        return False, "um slug inexistente também respondeu 'ready'"
    return True, f"teste -> {teste['status_bruto']}; inexistente -> {inexistente['status_bruto']} (distinguíveis)"


def veredito_list_files():
    problemas = []
    for nome, c in CONTROLES.items():
        if nome.startswith("teste") or nome.startswith("backdoor-segredo-t2"):
            continue
        if c["list"] is None:
            problemas.append(f"listagem não reconhecida para {nome}")
        if c["list"] or c["files"]:
            problemas.append(f"{nome} aparece como existente (list={c['list']}, files={c['files']})")
    if not FINAL_TESTE["list"]:
        problemas.append(f"o dataset de teste não aparece no list --mine no fim (list={FINAL_TESTE['list']})")
    if not FINAL_TESTE["files"]:
        problemas.append(f"files não mostra leia.txt no fim ({FINAL_TESTE['files_bruto']})")
    if PRIMEIRO["download_ok"] is None:
        problemas.append("o download nunca funcionou")
    if any(not ok for _, ok in DOWNLOADS):
        problemas.append("files mostrou o arquivo antes de o download funcionar: files sozinho não é sinal de pronto")
    return not problemas, problemas


ok_s, motivo_s = veredito_status(CONTROLES["inexistente (slug aleatório)"], FINAL_TESTE)
ok_s2, motivo_s2 = veredito_status(NOVO["inexistente"], NOVO["teste"])
ok_lf, problemas_lf = veredito_list_files()

print("\n======== VEREDITO ========")
print(f"1. `status` utilizável com o CLI instalado: {'SIM' if ok_s else 'NÃO'} — {motivo_s}")
print(f"   `status` utilizável com o CLI atualizado: {'SIM' if ok_s2 else 'NÃO'} — {motivo_s2}")
print(f"2. `list` + `files` (+ download) bastam para existência e prontidão: {'SIM' if ok_lf else 'NÃO'}")
for p_ in problemas_lf:
    print(f"   - {p_}")
print(f"   linha do tempo após o create: list {PRIMEIRO['list']} s | files {PRIMEIRO['files']} s | "
      f"download OK {PRIMEIRO['download_ok']} s | status ready {PRIMEIRO['status_ready']} s")
print("   (se list aparece só depois de files, um dataset 'processando' é indistinguível de 'inexistente' "
      "por list/files: ver tempos acima)")
print("   sinais de controle:")
for nome, c in CONTROLES.items():
    print(f"     {nome}: list={c['list']} files={c['files']} ({c['files_bruto']}) status={c['status_bruto']}")

print("\n======== RESUMO DAS SAÍDAS BRUTAS ========")
for rotulo, cmd, rc, out, err in REGISTRO:
    linhas = [l for l in (out + "\n" + err).splitlines() if l.strip() and "outdated" not in l.lower()]
    print(f"[{rc}] {rotulo}: {' | '.join(linhas)[:300]}")
