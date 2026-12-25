from maintidoc import approval

U, E, T, D = "tech.amine", "SAN-LAB-2000", "Alerte AL-01", "Chemin FC degrade"


def test_token_valide():
    tok = approval.make_token(U, E, T, D)
    assert approval.verify_token(tok, U, E, T, D) == (True, "ok")


def test_token_lie_au_contenu():
    tok = approval.make_token(U, E, T, D)
    assert approval.verify_token(tok, U, E, T, D + " modifié")[0] is False
    assert approval.verify_token(tok, U, E, "autre titre", D)[0] is False
    assert approval.verify_token(tok, U, "SAN-LAB-1000", T, D)[0] is False


def test_token_lie_a_l_utilisateur():
    assert approval.verify_token(approval.make_token(U, E, T, D), "resp.salma", E, T, D)[0] is False


def test_token_expire():
    tok = approval.make_token(U, E, T, D, now=1_000_000)
    ok, why = approval.verify_token(tok, U, E, T, D, now=1_000_000 + approval.TOKEN_TTL_SECONDS + 1)
    assert not ok and "expiré" in why


def test_token_falsifie_ou_absent():
    assert approval.verify_token("", U, E, T, D)[0] is False
    assert approval.verify_token("123.abcdef", U, E, T, D)[0] is False
    assert approval.verify_token(approval.make_token(U, E, T, D, secret=b"autre-secret"), U, E, T, D)[0] is False


def test_idempotence_depend_du_contenu_pas_du_temps():
    assert approval.idempotency_key(U, E, T, D) == approval.idempotency_key(U, E, T, D)
    assert approval.idempotency_key(U, E, T, D) != approval.idempotency_key(U, E, T, D + "!")
