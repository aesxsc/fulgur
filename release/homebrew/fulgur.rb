class Fulgur < Formula
  desc "Lossless GPU and CPU compressor for files, streams, and directories"
  homepage "https://github.com/aesxsc/fulgur"
  url "https://github.com/aesxsc/fulgur/releases/download/v0.1.0/fulgur-0.1.0.tar.gz"
  sha256 "32820fc31f32ea0eff011490b264c871fb14bfd8f2a928d71d319b45204b14c4"
  license "BSD-3-Clause"

  livecheck do
    url :stable
    strategy :github_latest
  end

  depends_on "cmake" => :build
  depends_on "ninja" => :build
  depends_on "libarchive"

  def install
    args = std_cmake_args + %W[
      -G Ninja
      -DBUILD_SHARED_LIBS=OFF
      -DFULGUR_BUILD_CLI=ON
      -DFULGUR_ARCHIVE=ON
      -DFULGUR_CUDA=OFF
      -DBUILD_TESTING=OFF
      -DLibArchive_INCLUDE_DIR=#{Formula["libarchive"].opt_include}
      -DLibArchive_LIBRARY=#{Formula["libarchive"].opt_lib}/libarchive.a
    ]
    # Fall back to shared Homebrew libarchive if the static archive is absent.
    unless File.exist?("#{Formula["libarchive"].opt_lib}/libarchive.a")
      args.reject! { |a| a.start_with?("-DLibArchive_") }
      args << "-DCMAKE_PREFIX_PATH=#{Formula["libarchive"].opt_prefix}"
    end

    system "cmake", "-S", ".", "-B", "build", *args
    system "cmake", "--build", "build"
    system "cmake", "--install", "build"
  end

  test do
    sample = testpath/"sample.txt"
    sample.write("fulgur homebrew roundtrip test\n" * 512)
    system bin/"fulgur", "--verify", "-l", "high", "-o", testpath/"sample.fg", sample
    system bin/"fulgur", "-d", "-o", testpath/"restored.txt", testpath/"sample.fg"
    assert_equal sample.read, (testpath/"restored.txt").read
    assert_match "fulgur #{version}", shell_output("#{bin}/fulgur --version")
  end
end
