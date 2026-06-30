"""
setup_users.py — Rane Assist user management CLI
=================================================
Run this script to create and manage engineer accounts.
Must be run from the project root (same folder as mcp_server.py).

Usage:
  python setup_users.py                          # interactive — add first admin
  python setup_users.py add                      # add a new user interactively
  python setup_users.py list                     # list all users
  python setup_users.py delete <username>        # remove a user
  python setup_users.py password <username>      # reset a user's password
"""

import sys
import uuid
import getpass
from datetime import datetime

from auth import init_db, get_db, hash_password, verify_password


def add_user(username=None, full_name=None, password=None, role=None):
    init_db()
    print("\n── Add New User ──────────────────────────────────")

    if not username:
        username  = input("Username (no spaces): ").strip()
    if not full_name:
        full_name = input("Full name:            ").strip()
    if not role:
        role_in   = input("Role [engineer/admin] (default: engineer): ").strip().lower()
        role      = role_in if role_in in ("engineer", "admin") else "engineer"
    if not password:
        while True:
            pw1 = getpass.getpass("Password:             ")
            pw2 = getpass.getpass("Confirm password:     ")
            if pw1 == pw2:
                password = pw1
                break
            print("Passwords don't match. Try again.")

    if not username or not full_name or not password:
        print("❌ Username, full name, and password are all required.")
        return

    conn = get_db()
    existing = conn.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()
    if existing:
        print(f"❌ Username '{username}' already exists.")
        conn.close()
        return

    user_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO users VALUES (?,?,?,?,?,?)",
        (user_id, username, full_name, hash_password(password), role,
         datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()
    print(f"\n✅ User '{username}' ({role}) created successfully.")


def list_users():
    init_db()
    conn = get_db()
    rows = conn.execute(
        "SELECT username, full_name, role, created_at FROM users ORDER BY created_at"
    ).fetchall()
    conn.close()

    if not rows:
        print("\nNo users found. Run: python setup_users.py add")
        return

    print(f"\n{'USERNAME':<20} {'FULL NAME':<28} {'ROLE':<12} CREATED")
    print("─" * 80)
    for r in rows:
        created = r["created_at"][:10]
        print(f"{r['username']:<20} {r['full_name']:<28} {r['role']:<12} {created}")
    print(f"\n{len(rows)} user(s) total.")


def delete_user(username):
    init_db()
    conn  = get_db()
    row   = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    if not row:
        print(f"❌ User '{username}' not found.")
        conn.close()
        return

    confirm = input(f"Delete user '{username}' ({row['full_name']})? [y/N]: ").strip().lower()
    if confirm != "y":
        print("Cancelled.")
        conn.close()
        return

    conn.execute("DELETE FROM users WHERE username=?", (username,))
    conn.commit()
    conn.close()
    print(f"✅ User '{username}' deleted.")


def reset_password(username):
    init_db()
    conn = get_db()
    row  = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    if not row:
        print(f"❌ User '{username}' not found.")
        conn.close()
        return

    print(f"\nResetting password for '{username}' ({row['full_name']})")
    while True:
        pw1 = getpass.getpass("New password:     ")
        pw2 = getpass.getpass("Confirm password: ")
        if pw1 == pw2:
            break
        print("Passwords don't match. Try again.")

    conn.execute(
        "UPDATE users SET password_hash=? WHERE username=?",
        (hash_password(pw1), username),
    )
    conn.commit()
    conn.close()
    print(f"✅ Password updated for '{username}'.")


def main():
    args = sys.argv[1:]

    if not args:
        # Interactive first-run setup
        init_db()
        conn  = get_db()
        count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        conn.close()

        if count == 0:
            print("\n── First-Time Setup ──────────────────────────────")
            print("No users found. Create the first admin account.\n")
            add_user(role="admin")
        else:
            print(f"\nAutoAssist has {count} user(s). Commands:")
            print("  python setup_users.py add               — add a user")
            print("  python setup_users.py list              — list all users")
            print("  python setup_users.py delete <username> — remove a user")
            print("  python setup_users.py password <username> — reset password")
        return

    cmd = args[0].lower()

    if cmd == "add":
        add_user()
    elif cmd == "list":
        list_users()
    elif cmd == "delete":
        if len(args) < 2:
            print("Usage: python setup_users.py delete <username>")
        else:
            delete_user(args[1])
    elif cmd == "password":
        if len(args) < 2:
            print("Usage: python setup_users.py password <username>")
        else:
            reset_password(args[1])
    else:
        print(f"Unknown command: {cmd}")
        print("Commands: add | list | delete | password")


if __name__ == "__main__":
    main()