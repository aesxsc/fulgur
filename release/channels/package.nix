{
  lib,
  stdenv,
  fetchurl,
  cmake,
  libarchive,
  releaseBase,
}:

stdenv.mkDerivation (finalAttrs: {
  pname = "fulgur";
  version = "0.1.0-beta.2";

  src = fetchurl {
    url = "${releaseBase}/fulgur-${finalAttrs.version}.tar.gz";
    hash = "sha256-N25fGiUWU7NlUgUZ99RjqZHgIlCpFYRR6d6meP4ErzA=";
  };

  nativeBuildInputs = [ cmake ];
  buildInputs = [ libarchive ];
  cmakeFlags = [
    (lib.cmakeBool "BUILD_SHARED_LIBS" true)
    (lib.cmakeBool "BUILD_TESTING" false)
    (lib.cmakeBool "FULGUR_CUDA" false)
    (lib.cmakeBool "FULGUR_ARCHIVE" true)
  ];

  doInstallCheck = stdenv.buildPlatform.canExecute stdenv.hostPlatform;
  installCheckPhase = ''
    runHook preInstallCheck
    mkdir sample
    printf 'Fulgur\n' > sample/input
    "$out/bin/fulgur" -a -o sample.tar.fg sample
    "$out/bin/fulgur" -x -o restored sample.tar.fg
    cmp sample/input restored/sample/input
    runHook postInstallCheck
  '';

  meta = {
    description = "Lossless compressor and C library for files, directories and streams";
    license = with lib.licenses; [ bsd3 bsd2 ];
    mainProgram = "fulgur";
    platforms = [ "x86_64-linux" ];
  };
})
