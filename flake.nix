{
  description = "Flake for github:mahyarmirrashed/alpha-zero";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";
    nixpkgs-basedpyright.url = "github:NixOS/nixpkgs/a0374025a863d007d98e3297f6aa46cc3141c2f0";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs =
    {
      self,
      nixpkgs,
      nixpkgs-basedpyright,
      flake-utils,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        basedpyright = nixpkgs-basedpyright.legacyPackages.${system}.basedpyright;

        pythonEnv = pkgs.python312.withPackages (
          ps: with ps; [
            mlflow
            numpy
            pytest
            torch
            typer
          ]
        );
      in
      {
        devShells.default = pkgs.mkShell {
          packages =
            with pkgs;
            [
              kubectl
              lefthook
              prettier
              pythonEnv
              ruff
            ]
            ++ [ basedpyright ];
          shellHook = ''
            export PYTHONDONTWRITEBYTECODE=1
            export KUBECONFIG="$PWD/.kube/config"
          '';
        };
      }
    );
}
